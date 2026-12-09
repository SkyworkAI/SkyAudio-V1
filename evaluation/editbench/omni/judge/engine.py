"""Batch the same round across recordings; keep every recording in a separate chat."""

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from .prompts import PROMPTS


def audio_config(config):
    config.thinker_config.audio_config.conv_chunksize = 16
    return config


def configure_audio_processor():
    # With the item cache disabled the benchmark processes all labeled waves together.
    # The default Qwen3 override in the pinned vLLM release pads each item separately.
    from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniThinkerMultiModalProcessor
    from vllm.model_executor.models.qwen3_omni_moe_thinker import Qwen3OmniMoeThinkerMultiModalProcessor

    Qwen3OmniMoeThinkerMultiModalProcessor._call_hf_processor = (
        Qwen2_5OmniThinkerMultiModalProcessor._call_hf_processor
    )


class Judge:
    def __init__(self, checkpoint, batch_size):
        import torch

        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        configure_audio_processor()
        free, total = torch.cuda.mem_get_info()
        self.engine = LLM(
            model=checkpoint,
            tokenizer=checkpoint,
            hf_overrides=audio_config,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=16384,
            max_num_seqs=batch_size,
            max_num_batched_tokens=2048,
            enforce_eager=True,
            gpu_memory_utilization=min(0.94, (free - 1536 * 1024**2) / total),
            kv_cache_memory_bytes=3758096384,
            seed=0,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            mm_processor_cache_gb=0,
            limit_mm_per_prompt={"audio": 3, "image": {"count": 1, "width": 28, "height": 28}, "video": 0},
        )

    def request(self, step):
        text, tracks, limit, schema = step
        content = [{"type": "text", "text": text}]
        for label, wave in tracks:
            content.extend([{"type": "text", "text": label}, {"type": "audio"}])
        messages = [{"role": "system", "content": PROMPTS["system"]}, {"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if prompt.count("<|audio_pad|>") != len(tracks):
            raise ValueError("Audio placeholders do not match the attachments")
        request = {"prompt": prompt, "multi_modal_data": {"audio": [(wave, 16000) for _, wave in tracks]}}
        format_args = {"structured_outputs": StructuredOutputsParams(json=schema)} if schema else {}
        return request, SamplingParams(temperature=0, max_tokens=limit, **format_args)

    def generate(self, steps):
        requests, params = zip(*(self.request(step) for step in steps))
        outputs = self.engine.generate(list(requests), list(params), use_tqdm=False)
        answers = []
        for req, param, output in zip(requests, params, outputs, strict=True):
            reply = output.outputs[0]
            # First allow a longer greedy answer. Apply repetition control only after truncation persists.
            room = 16384 - len(output.prompt_token_ids) - 16
            for factor, penalty in (
                (2, 1.0),
                (4, 1.0),
                (3, 1.05),
                (4, 1.12),
                (3, 1.18),
                (3, 1.25),
                (4, 1.35),
            ):
                if reply.finish_reason != "length":
                    break
                retry = param.clone()
                retry.max_tokens = min(param.max_tokens * factor, room)
                if retry.max_tokens <= 0:
                    raise ValueError("No context space remains for this response")
                retry.repetition_penalty = penalty
                if penalty >= 1.25:
                    retry.frequency_penalty = 0.18
                if penalty >= 1.35:
                    retry.presence_penalty = 0.25
                reply = self.engine.generate([req], retry, use_tqdm=False)[0].outputs[0]
            if reply.finish_reason != "stop" or not reply.text.strip():
                raise ValueError(f"Incomplete Omni response ({reply.finish_reason})")
            answers.append(reply.text.strip())
        return answers
