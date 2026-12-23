# J6a: changes after the freeze

One line a changed file: `<file> <old sha256> <new sha256> <date> <reason>`. A line added after the first launch gives
the one word `sealed` as its reason until the seal ends, whatever changed, and the launcher refuses any other line.

j6c_job.py ead8008d60ae0f73bd27d51959d653ba5ac9775678ee75083e0d42fc5ce98bc8 1bf259666cfb697f9516059d1d2fee5ec773b1380a9ddbb2ffdcb0f1b0ab0f58 2026-12-23 the author chose 16 rounds a step for the main runs
j6_reduce.py 6cd4fa5a5f145ae7fd30c6d6c49b223e73fe73d72685b1ffed6b86fb08d2007e f95cbea358cd00c15fcd6fff13c2cb8b83cf1efa9d90128a150178aca0e7afe9 2026-12-23 the reader takes 8 rounds in the pilot and 16 in the main runs
JOB_PINS.md 7aa0cd0fbda33b191c34a4dfc5ee621fe86fe34fbf31d5c9cb8e2e05680576b4 44000dbf364bd0c275c280e6c552aca56be1e61602b01d6096a4a329b16b7318 2026-12-23 names the new commit and its files
