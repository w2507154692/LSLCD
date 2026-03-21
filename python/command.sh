#!/bin/bash

python demo_chromas_parallel.py --chromas 2 --cfa_name bayer --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 2 --cfa_name bayer --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 2 --cfa_name circ4 --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 2 --cfa_name circ4 --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 3 --cfa_name compton --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 3 --cfa_name compton --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 2 --cfa_name honda --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 2 --cfa_name honda --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 3 --cfa_name huawei --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 3 --cfa_name huawei --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 3 --cfa_name kumar --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 3 --cfa_name kumar --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 2 --cfa_name ours --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 2 --cfa_name ours --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 3 --cfa_name ours3 --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 3 --cfa_name ours3 --dataset_name low_light --workers 12

python demo_chromas_parallel.py --chromas 2 --cfa_name wang --dataset_name kodak --workers 12
python demo_chromas_parallel.py --chromas 2 --cfa_name wang --dataset_name low_light --workers 12