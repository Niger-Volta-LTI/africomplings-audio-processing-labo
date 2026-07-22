## Top Audio Processing Tasks with SoX/SoXi

| #  | Task                               | Example Command (SoX)                                                           |
|----|------------------------------------|---------------------------------------------------------------------------------|
| 1  | Display Basic file & codec details | `soxi input`.wav                                                                |
| 2  | Audio Format Conversion            | `sox input.wav output.mp3` (convert WAV to MP3)                                 |
| 3  | Resampling                         | `sox input.wav -r 16000 output.wav` (resample to 16kHz)                         |
| 4  | Changing Bit Depth                 | `sox input.wav -b 24 output.wav` (convert to 24-bit)                            |
| 5  | Down-mix                           | `sox input.wav -c 1 output.wav` (mix stereo to mono)                            |
| 6  | Normalizing Audio                  | `sox input.wav output.wav norm` (normalize to clip max volume)                  |
| 7  | Volume Adjustment                  | `sox input.wav output.wav vol 0.5` (halve volume)                               |
| 8  | Trimming Audio                     | `sox input.wav output.wav trim 10 20` (keep 10-20 seconds)                      |
| 9  | Silence Removal                    | `sox input.wav output.wav silence 1 0.1 1% reverse silence 1 0.1 1% reverse`    |
| 10 | Noise Reduction                    | `sox input.wav output.wav noisered noise.profile 0.21` (requires noise profile) |
