# Underwater Acoustic OFDM Project

This repository records an underwater acoustic communication project that is being developed in phases.

## Project Progress

- Phase 1: completed locally, focused on a real-channel replay OFDM receiver chain.
- Phase 2: pending, controllable simulation environment for data generation and augmentation.
- Phase 3: pending, paper-aligned statistical channel reproduction.
- Phase 4: pending, delay-Doppler modeling foundation for OTFS research.

## Phase 1 Scope

Phase 1 is the current working baseline. It focuses on:

- `uwa-channels` real-channel replay
- OFDM transmit/receive chain
- synchronization
- downconversion, filtering, and resampling
- FFT demodulation
- BER analysis and visualization

## Main Files

- `plan_one.py`: Phase 1 main script
- `stage1_results.npz`: saved outputs from Phase 1 runs
- `stage1_ber_curve.png`: BER curve generated from Phase 1
- `phase_one_.md`: Phase 1 notes and fix log
- `phase_two.md`: Phase 2 notes
- `phase_three.md`: Phase 3 notes
- `phase_four.md`: Phase 4 notes

## Data Directory

The repository includes the channel replay data used by Phase 1:

- `uwa_channels/blue/blue_1.mat`
- `uwa_channels/blue/blue_1_noise.mat`
- `uwa_channels/blue/blue_2.mat`
- `uwa_channels/blue/blue_2_noise.mat`
- `uwa_channels/blue/blue_3.mat`
- `uwa_channels/blue/blue_3_noise.mat`
- `uwa_channels/blue/blue_4.mat`
- `uwa_channels/blue/blue_4_noise.mat`
- `uwa_channels/blue/blue_5.mat`
- `uwa_channels/blue/blue_5_noise.mat`

## Current Parameter Snapshot

- carrier frequency: `fc = 13000`
- bandwidth: `B = 10000`
- sampling rate: `fs = 48000`
- OFDM size: `N = 1024`
- cyclic prefix: `CP = 256`
- pilot spacing: `8`
- preamble duration: `0.05 s`
- guard interval: `0.05 s`
- random seed: `20260423`
- frames per SNR point: `20`
- equalizer mode: `MMSE`

## How to Run

Run the phase 1 script directly:

```bash
python plan_one.py
```

The script uses the local `uwa_channels` data folder and writes results to:

- `stage1_results.npz`
- `stage1_ber_curve.png`

## Notes

- Phase 1 is designed to be reproducible and to support later DNN-OFDM input/output preparation.
- The later phase documents are kept in the repository as working notes and will be filled in progressively.
- Experimental parameters are kept explicit in the main script so they can be adjusted without hidden defaults.
