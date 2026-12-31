# kvflip: single-bit faults in cuSZp-compressed KV caches
 
What happens to an LLM's output when one bit flips in its KV cache, and does it matter whether the cache is compressed?
 
[cuSZp](https://github.com/szcompressor/cuSZp) stores one size byte per block of 32 values. The decoder finds each block by summing the sizes of all earlier blocks, so one wrong size byte shifts everything after it.
 
![Outcomes of one flipped bit](two_model_bitflips.png)
 
## Results
 
Error bound: 0.1% of each tensor's value range. 100 BoolQ prompts, 4 output tokens, 1,000 flips per row. With no fault, compressed caches gave the same text as uncompressed ones on 99 of 100 prompts (Phi-3.5-mini) and 100 of 100 (Qwen2.5-7B).
 
| Model | Fault target | Output broke (NaN) | Text changed silently | Yes/no answer changed silently | Caught by size check |
|---|---|---|---|---|---|
| Phi-3.5-mini | Plain mode, size byte | 48.9% | 19.3% | 11.9% | 1000/1000 |
| Phi-3.5-mini | Fixed mode, size byte | 46.5% | 3.8% | 2.2% | 1000/1000 |
| Phi-3.5-mini | Data bits, both modes | 0/2000 | 0/2000 | 0/2000 | 0/2000 |
| Phi-3.5-mini | Raw fp16 | 1.5% | 0.0% | 0.0% | 0/1000 |
| Qwen2.5-7B | Plain mode, size byte | 44.1% | 23.0% | 10.6% | 1000/1000 |
| Qwen2.5-7B | Fixed mode, size byte | 45.7% | 6.2% | 1.6% | 1000/1000 |
| Qwen2.5-7B | Data bits, both modes | 0/2000 | 5/2000 | 1/2000 | 0/2000 |
| Qwen2.5-7B | Raw fp16 | 2.0% | 0.5% | 0.3% | 0/1000 |
 
- **Size check:** compare the stream length implied by the size bytes with the length stored at compression time. It needs no extra storage. It cannot see data-bit flips.
- **Total risk:** size bytes are about 3% of the stream at this bound. A flip at a random place in the smaller, compressed cache does about 0.4 to 0.8 times the damage of one in the raw cache.
 
## Run it
 
Needs Python 3.11 or later.
 
```bash
pip install torch transformers==5.27.1 accelerate numpy
git clone https://github.com/hyfshishen/LLMFI      # provides the BoolQ prompts
python kvflip.py selftest                          # no GPU or download needed
python kvflip.py run --model Qwen/Qwen2.5-0.5B-Instruct --rel 0.001 --trials 100 --n-prompts 20 --out runs/test.jsonl
python kvflip.py summary results/*_rel0.001_seed1.jsonl
```
 
On a Modal A100, `modal_app.py` also builds the real cuSZp library and compares it with this code:
 
```bash
modal run modal_app.py::check
modal run --detach modal_app.py::full --rel 0.001
```
 
## How it works
 
1. Run the prompt once and save the KV cache.
2. Compress every tensor with the cuSZp 1D layout, `fixed` or `plain` mode.
3. Flip one random bit in one tensor's stream, decompress, and decode greedily.
4. Compare the output with the same cache format without a fault.
 
`kvflip.py` re-implements the cuSZp 1D f32 layout in PyTorch. On an A100, its streams matched cuSZp commit `b5d880f` byte for byte on a random test array, and its output agreed with the library in all 80 faulty decodes tested (`check.txt`).
 
## Limits
 
- Accuracy is not measured. The prompt file has no answer key, so results are changes against a fault-free run.
- Faults are single bit flips in stored data. ECC memory corrects many of these.
- Two models, one task, very short outputs.
- Reads past the end of a stream are treated as zeros. A GPU could crash instead.
- At a 1% error bound, compression alone changed Qwen2.5-7B's text on 99 of 100 prompts, so that setting is too loose.
 
## Credits
 
Compression format: [cuSZp](https://github.com/szcompressor/cuSZp). Prompts: [LLMFI](https://github.com/hyfshishen/LLMFI).
 
