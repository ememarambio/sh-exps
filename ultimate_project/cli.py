# src/ultimate_project/cli.py

import argparse

def parse_args():
    p = argparse.ArgumentParser()
    # linear model testing
    p.add_argument("--linear", action="store_true",
                   help="Use linear MAP reconstructor for testing")
    p.add_argument("--calib-shards", type=str, default=None,
                   help="shards for interaction matrix")
    p.add_argument("--calib-batch-size", type=int,
                   help="batch size for calibration of interaction matrix")
    # general
    p.add_argument("--shards", type=str, required=True)
    p.add_argument("--path-to-wds-stats", type=str, required=True,
                   help="Path to a txt file containing the mean and std of the WDS dataset training split")
    p.add_argument("--val-shards", type=str, default=None,
                   help="validation shards for LR test / short sweeps")
    p.add_argument("--test-shards", type=str, default=None,
                   help="test shards for final evaluation of best model")
    p.add_argument("--test-output-dir", type=str, default="test_results",
                   help="Directory to save test results")
    p.add_argument("--mode", type=str, default="train",
                   choices=["train", "lr_range_test", "const_lr_sweep", "test", "noisetest", "klvariance"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--nsubaps", type=int, required=True)
    p.add_argument("--val-batch-size", type=int, default=4,
                   help="validation batch size; can be smaller than training batch size")
    p.add_argument("--steps-per-epoch", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--shuffle", type=int, default=10000)
    p.add_argument("--shardshuffle", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--clip-grad", type=float, default=0.0)
    p.add_argument("--save-every", type=int, default=1)
    p.add_argument("--outdir", type=str, default="checkpoints")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--unet", action="store_true",
                   help="Use U-Net architecture")
    p.add_argument("--densevit", action="store_true",
                   help="Use denseViT architecture instead of SHViT")
    p.add_argument("--no-tqdm", action="store_true",
                   help="disable tqdm progress bars")
    p.add_argument("--tqdm-mininterval", type=float, default=5,
                   help="minimum seconds between tqdm refreshes")
    p.add_argument("--cooldown-steps", type=int, default=0,
                   help="Number of steps at end of training to linearly cooldown LR to zero.")
    p.add_argument("--warmup-steps", type=int, default=0,
                   help="Linear warmup optimizer-update steps for main training (0 disables warmup).")
    p.add_argument("--warmup-init-lr", type=float, default=1e-6, 
                   help="Starting LR for linear warmup in the main training loop.")
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--resume", type=str, default=None, 
                   help="Path to a checkpoint to resume from.")
    p.add_argument("--auto-resume", action="store_true",
                   help="Automatically resume from the latest epoch-*.pt checkpoint in --outdir.")
    p.add_argument("--no-resume-opt", action="store_true",
                   help="Load model weights only; do not restore optimizer/scheduler/scaler/global_step.")
    p.add_argument("--resume-strict", action="store_true",
                   help="Load model weights with strict=True (default behavior for exact resumes).")
    p.add_argument("--constant-lr", action="store_true",
                   help="Use a constant lr, only when resuming a run.")
    p.add_argument("--tb-logdir", type=str, default=None,
                   help="Tensorboard run logging directory. Used in training runs.")
    p.add_argument("--savefigpath", type=str, default=None,
                   help="Path to save training progress pngs. Only used in train mode.")
    p.add_argument("--testing-weights-path", type=str, default=None,
                   help="Path to model weights checkpoint for testing. Only used in test mode.")
    # precision
    p.add_argument("--precision", type=str, default="bf16",
                   choices=["fp32", "fp16", "bf16"])

    # lr range test
    p.add_argument("--lr-min", type=float, default=1e-6)
    p.add_argument("--lr-max", type=float, default=3e-2)
    p.add_argument("--lr-test-steps", type=int, default=800)
    p.add_argument("--lr-beta", type=float, default=0.98,
                   help="EMA smoothing for LR finder loss curve")
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--diverge-factor", type=float, default=4.0)
    p.add_argument("--lr-log-csv", type=str, default="lr_range_test.csv")

    # short constant-lr sweep
    p.add_argument("--qr-trace-dir", type=str, default="adamw_quasi_random_search_traces",
                   help="directory under outdir for per-trial loss trace CSVs")
    p.add_argument("--qr-trace-csv", type=str, default="adamw_quasi_random_search_traces.csv",
                    help="per-step train/val traces for every quasi-random AdamW trial")
    p.add_argument("--qr-draws", type=int, default=25,
               help="number of quasi-random AdamW trials")
    p.add_argument("--qr-beta1-min", type=float, default=0.85)
    p.add_argument("--qr-beta1-max", type=float, default=0.99)
    p.add_argument("--qr-lr-min", type=float, default=None,
                help="optional manual lower LR bound; otherwise inferred from lr_range_test CSV")
    p.add_argument("--qr-lr-max", type=float, default=None,
                help="optional manual upper LR bound; otherwise inferred from lr_range_test CSV")
    p.add_argument("--adamw-beta2", type=float, default=0.999)
    p.add_argument("--adamw-eps", type=float, default=1e-8)
    p.add_argument("--qr-log-csv", type=str, default="adamw_quasi_random_search.csv")
    p.add_argument("--trial-seed", type=int, default=None,
                help="if set, overrides args.seed for short-search reproducibility")
    p.add_argument("--sweep-steps", type=int, default=800)
    p.add_argument("--qr-warmup-steps", type=int, default=0,
                   help="Linear warmup steps for each short AdamW trial (0 disables warmup).")
    p.add_argument("--qr-warmup-init-lr", type=float, default=1e-6, 
                   help="Starting LR for linear warmup in each short AdamW trial.")
    p.add_argument("--qr-weight-decay-min", type=float, default=1e-6, 
                   help="Lower AdamW weight-decay bound for quasi-random search.")
    p.add_argument("--qr-weight-decay-max", type=float, default=1e-1,
                   help="Upper AdamW weight-decay bound for quasi-random search.")

    return p.parse_args()


