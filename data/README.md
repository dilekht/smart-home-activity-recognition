# Data

This repository does **not** include the raw ARAS dataset. The dataset is
a third-party resource (Alemdar et al., 2013) with its own distribution
terms; we point to the official source rather than redistribute it.

**Download the ARAS dataset from:** http://aras.cmpe.boun.edu.tr/

## Expected directory structure

All scripts in `verification/` expect the data laid out as:

```
data/
├── HouseA/
│   ├── DAY_1.txt
│   ├── DAY_2.txt
│   ├── ...
│   └── DAY_30.txt
└── HouseB/
    ├── DAY_1.txt
    ├── DAY_2.txt
    ├── ...
    └── DAY_30.txt
```

Each `DAY_N.txt` file contains 86,400 rows (one per second), with 22
whitespace-separated integer columns: 20 binary sensor readings followed
by the two residents' activity labels (see `verification/common.py`'s
`load_house()` for the exact parsing logic).

## Running the scripts

Scripts are run from inside `verification/`, with paths to the data
given relative to that location, e.g.:

```bash
cd verification
python step9_paper_reproduction.py --house_a ../data/HouseA --house_b ../data/HouseB --tag corrected
```
