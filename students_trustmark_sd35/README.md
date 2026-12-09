# Students on the TrustMark SD3.5 teacher (separate copy)

Exact copy of the package running on .21 at `/var/lib/sd35_trustmark/students_pkg` (work dir `/var/lib/sd35_trustmark/students`):
`radioactive_students` + verifier `trustmark` (author TrustMark-Q decoder, 100 raw bits, threshold 60 matches).

    VERIFIER=trustmark WORK=<work> GPU=1 MIN_FREE_GB=25 USE_CURRENT_PYTHON=1 PY_BIN=/var/lib/vllm/env/bin/python bash run.sh

`radioactive_students/` (the committed SD3.5 flows) is unchanged.
