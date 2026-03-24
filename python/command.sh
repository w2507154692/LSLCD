#!/bin/bash

python demo_chromas_parallel.py --cfa_name bayer --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name bayer --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name circ4 --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name circ4 --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name compton --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name compton --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name honda --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name honda --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name huawei --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name huawei --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name kumar --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name kumar --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name ours --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name ours --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name ours3 --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name ours3 --dataset_name low_light --workers 8

python demo_chromas_parallel.py --cfa_name wang --dataset_name kodak --workers 8
python demo_chromas_parallel.py --cfa_name wang --dataset_name low_light --workers 8