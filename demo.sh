#!/bin/bash

export PYTHONPATH=`(cd ../ && pwd)`:`pwd`:$PYTHONPATH

python demo.py --resize 640 --ckpt ./checkpoints/StereoAnyVideo_MIX.pth --path data/datasets/sample_flex_endo --output_path ./demo_output/
