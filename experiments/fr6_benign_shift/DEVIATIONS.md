# FR-6 (C25) deviations

Empty at the freeze. Each deviation after the freeze gets a dated entry here, committed before the launch or analysis
it affects. A pin that moves gets one row in a fenced block whose info string is `pins-deviation`, in the form
`PIN <path> <old sha256> <new sha256> <YYYY-MM-DD> <reason>`. The launcher reads those rows at the launch commit
(launch_fr6_aws.py, parse_deviations and effective_pins). A planned run that was never launched gets one row in a
fenced block whose info string is `not-run`, in the form `NOTRUN <run id> <YYYY-MM-DD> <reason>`. analyze_fr6.py reads
those rows and refuses while any other planned run is missing (PRESPEC.md section 5).
