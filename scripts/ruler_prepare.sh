#!/bin/zsh
# Generate the 13 RULER (v1) tasks with the official generators (NVIDIA/RULER @ 92663ff, third_party/RULER-92663ff),
# Qwen3-8B-Base tokenizer, base template, seed 42. Usage: scripts/ruler_prepare.sh <max_seq_length> <num_samples> <out_dir>
LEN=$1; N=$2; OUT=$3
RULER=${THIRD_PARTY:-../third_party}/RULER-92663ff/scripts
export PATH=/tmp/pyshim:$PATH SSL_CERT_FILE=$(python3 -c "import certifi; print(certifi.where())")
mkdir -p $OUT
cd $RULER/data
for T in niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2; do
  [ -f $OUT/$T/test.jsonl ] && { echo "$T exists"; continue; }
  python3 prepare.py --save_dir $OUT --benchmark synthetic --task $T --subset test --tokenizer_path Qwen/Qwen3-8B-Base \
    --tokenizer_type hf --max_seq_length $LEN --model_template_type base --num_samples $N --random_seed 42 > $OUT/prepare_$T.log 2>&1
  # prepare.py exits 0 even when its generator fails: check the output itself
  if [ -f $OUT/$T/test.jsonl ] && [ $(wc -l < $OUT/$T/test.jsonl) -eq $N ]; then echo "$T ok $N"; else echo "$T FAILED"; tail -5 $OUT/prepare_$T.log; fi
done
echo "RULER PREPARE DONE"
