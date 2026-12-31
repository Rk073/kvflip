# Lab 2 – Physical Adversarial Attack: setup

Do this **at home, before lab day**. The install downloads about 600 MB, so it would not work on the classroom Wi-Fi. You already have conda from Lab 1.

## What's in this folder

| File | Purpose |
|---|---|
| `environment.yml`, `requirements.txt` | The Python environment for the lab |
| `check_setup.ipynb` | Checks that your setup works |
| `Physical_Adversary.ipynb` | The lab notebook |
| `trained_model.h5` | The traffic sign model (download it from Canvas into this folder) |
| `benign_XX.png` | Your group's traffic sign image. You get it on lab day; it is not needed for setup |

## 1. Install (once, about 10–20 minutes)

Open **Anaconda Prompt** (Windows) or **Terminal** (macOS/Linux), go to this folder, and run:

```bash
cd path/to/lab2
conda env create -f environment.yml
```

If you get an error saying `advlab` already exists, run `conda env update -f environment.yml --prune` instead.

## 2. Start the notebook

```bash
conda activate advlab
jupyter lab
```

A browser tab opens. Open the notebooks from the file list on the left. If you use VS Code instead, open the folder and pick the **advlab** kernel (top right of the notebook).

## 3. Check your setup

Open `check_setup.ipynb` and run all cells (**Run → Run All Cells**). You are ready when the last cell prints **ALL CHECKS PASSED**.

## On lab day

1. Open a terminal, `cd` to this folder, run `conda activate advlab`, then `jupyter lab`.
2. Download your group's `benign_XX.png` from Canvas into this folder.
3. Open `Physical_Adversary.ipynb` and set `GROUP` in the first code cell.
4. Everything else runs on your laptop. You only need the internet to download your image and to submit on Canvas.

## Fallback: Google Colab

If you couldn't install the environment, open `Physical_Adversary.ipynb` in Colab (**File → Upload notebook**) and run the cells in order. The setup cell installs what's missing and asks you to upload `trained_model.h5` and your `benign_XX.png`. Colab files are deleted when the runtime disconnects, so upload them again if the connection drops.

## Troubleshooting

* **`conda: command not found`** – On Windows, use *Anaconda Prompt* rather than the normal Command Prompt. On macOS/Linux, run `conda init` once, then reopen the terminal.
* **The check says "Wrong Python"** – The notebook is using the wrong kernel. Choose **advlab** in *Kernel → Change Kernel*.
* **`trained_model.h5 is not in this folder`** – Put the model file next to the notebook, not in a subfolder.
* **Intel Mac** – This works. pip installs TensorFlow 2.16, the last release for Intel Macs.
