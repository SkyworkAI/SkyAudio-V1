# Quantitative metric coverage

The quantitative evaluation covers **17 metrics, 45 tasks, and 1,306 distinct requests**. The table lists the metric identifiers used in the score files. Each count is the number of requests annotated for that metric and task. A request can contribute to more than one metric.

| Metric | Task ID | Task | Annotated requests |
|---|---|---|---:|
| `CER` (Character error rate) | `T2-16` | Replace foreground | 10 |
| `CER` (Character error rate) | `T4-14-1` | Convert an instrument to singing | 30 |
| `CER` (Character error rate) | `T7-01` | Add a new speaker | 30 |
| `CER` (Character error rate) | `T7-05` | Remove speaker | 2 |
| `CER` (Character error rate) | `T7-06` | Remove a speaker in a time span | 9 |
| `CER` (Character error rate) | `T7-09` | Extract speaker | 7 |
| `CER` (Character error rate) | `T7-11` | Isolate a speaker in a time span | 4 |
| `CER` (Character error rate) | `T9-01` | Insert phrase | 10 |
| `CER` (Character error rate) | `T9-03` | Delete phrase | 5 |
| `CER` (Character error rate) | `T9-05` | Replace phrase | 16 |
| `CER` (Character error rate) | `T9-08` | Rewrite speech in a specified language | 20 |
| `CER` (Character error rate) | `T9-09` | Extract phrase | 12 |
| `CER` (Character error rate) | `T9-10` | Replace sentence | 16 |
| `CER` (Character error rate) | `T9-11` | Replace segment | 7 |
| `CER` (Character error rate) | `T10-19` | Reorder dialogue turns | 19 |
| `CER` (Character error rate) | `lyrics` | Edit lyrics | 30 |
| `WER` (Word error rate) | `T2-16` | Replace foreground | 20 |
| `WER` (Word error rate) | `T7-05` | Remove speaker | 27 |
| `WER` (Word error rate) | `T7-06` | Remove a speaker in a time span | 21 |
| `WER` (Word error rate) | `T7-09` | Extract speaker | 23 |
| `WER` (Word error rate) | `T7-11` | Isolate a speaker in a time span | 26 |
| `WER` (Word error rate) | `T9-01` | Insert phrase | 20 |
| `WER` (Word error rate) | `T9-03` | Delete phrase | 25 |
| `WER` (Word error rate) | `T9-05` | Replace phrase | 14 |
| `WER` (Word error rate) | `T9-08` | Rewrite speech in a specified language | 10 |
| `WER` (Word error rate) | `T9-09` | Extract phrase | 18 |
| `WER` (Word error rate) | `T9-10` | Replace sentence | 14 |
| `WER` (Word error rate) | `T9-11` | Replace segment | 23 |
| `WER` (Word error rate) | `T10-19` | Reorder dialogue turns | 11 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-04` | Remove a sound event | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-05` | Remove a sound effect | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-06` | Remove ambience | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-07` | Remove foreground | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-08` | Remove background | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-09` | Isolate a sound event | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-10` | Isolate ambience | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-11` | Extract foreground | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T2-12` | Extract background | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T4-06` | Remove an instrument stem | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T4-07` | Remove singing vocals | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T4-08` | Remove accompaniment | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T4-10` | Isolate an instrument stem | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T4-11` | Isolate singing vocals | 30 |
| `SI-SDR` (Scale-invariant signal-to-distortion ratio) | `T4-12` | Isolate accompaniment | 30 |
| `RAE` (Relative amplitude error) | `T1-03` | Adjust loudness and energy | 24 |
| `RAE` (Relative amplitude error) | `T8-07` | Adjust voice level | 30 |
| `RDE` (Relative duration error) | `T8-03` | Adjust speaking rate | 30 |
| `RDE` (Relative duration error) | `tempo` | Change tempo | 30 |
| `frame_pitch` (Frame-level pitch shift error) | `T8-04` | Shift vocal pitch | 30 |
| `frame_pitch` (Frame-level pitch shift error) | `pitch` | Transpose the music | 30 |
| `voiced_miss_rate` (Voiced-frame miss rate) | `T8-04` | Shift vocal pitch | 30 |
| `beat_period` (Relative beat-period error) | `tempo` | Change tempo | 30 |
| `band_energy_curve` (Frequency-band energy curve error) | `T1-01` | Shape spectral balance | 24 |
| `passband_ratio` (Passband-to-stopband energy ratio error) | `T1-02` | Filter the bandwidth | 21 |
| `crest_factor` (Crest factor error) | `T1-04` | Compress or expand dynamic range | 30 |
| `log_spectral_distance` (Log-spectral distance) | `T1-05` | Adjust saturation and distortion | 22 |
| `spectral_centroid` (Spectral centroid error) | `bright` | Adjust brightness | 30 |
| `low_mid_energy` (Low-mid frequency energy error) | `warm` | Adjust warmth | 30 |
| `mid_band_ratio` (Mid-band energy ratio error) | `distortion` | Adjust musical distortion | 30 |
| `decay_time` (Reverberation decay time error) | `T1-06` | Control reverberation | 14 |
| `echo_delay` (Echo delay error) | `T1-06` | Control reverberation | 3 |
