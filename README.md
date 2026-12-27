# Iris · Facial recognition project

A PyTorch metric-learning experiment and a local FastAPI application. The trained 128-dimensional encoder is included. You can open the web app without LFW or training. It starts with an empty gallery. The notebooks contain the runnable project stages, explanations and measured outputs.

## Quick start on Windows

Extract the entire ZIP to a writable folder. Use 64-bit Python 3.12. Double-click **start.bat** or run the following command in PowerShell from the extracted project folder.

```powershell
.\start.bat
```

The first launch creates a virtual environment and installs the Python dependencies. Allow time for PyTorch to download. After the server reports startup, open [the dashboard](http://127.0.0.1:8000). Keep the terminal open and use Ctrl+C to stop. The app serves its CSS and JavaScript locally.

## Jupyter route

Open **notebooks/00_Start_Here.ipynb** in local Jupyter or VS Code with Python 3.12. Choose Run All. The launcher uses the bundled weights and opens a local server in the kernel. Follow the link in the output. Run the last cell with STOP_SERVER set to True or shut down that kernel to stop. Choose either this route or the terminal server. A remote notebook runtime cannot open your laptop's webcam through its own localhost.

To create a dedicated Jupyter environment on Windows, use these commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

On macOS or Linux, use python3.12 -m venv .venv and substitute .venv/bin/python for the Windows executable. The terminal equivalent after installation is shown below.

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Use a local Python 3.12 environment with the listed packages. A compatible CUDA build of PyTorch is detected automatically. The recorded training runs used a CPU.

## Notebook map

| File in notebooks/ | Purpose |
| --- | --- |
| 00_Start_Here.ipynb | Check the saved model, launch FastAPI and open the dashboard |
| 01_LFW_and_Triplets.ipynb | Download and validate LFW, inspect class imbalance, build triplets |
| 02_Training_and_Calibration.ipynb | CNN, manual loss, online mining, trials, saved weights and rejection calibration |
| 03_Independent_Testing.ipynb | Frozen inference, pair audit, ROC, PCA, errors and identification |
| 04_Web_App_and_Integration.ipynb | Recognition pipeline, isolated HTTP checks, gallery and stream tests |

The separate test_model.py file satisfies the independent testing requirement. The app imports shared code from src/ and backend/. The HTML, CSS, jQuery, compiled Tailwind utilities and Bootstrap stylesheet live in frontend/. The artifacts/ folder holds the weights, split manifest, identity index and calibration settings. The full archive includes the best checkpoint for each trial, with optimizer and scheduler state. The results/ folder contains per-epoch histories, summary JSON, pair decisions and plots. Tests use temporary databases. data/ holds a locally generated cache, and runtime/ holds your private SQLite gallery. Neither dataset nor gallery belongs in Git.

## Demo

1. Open Image with no enrolments. Upload a photo of yourself. A detected face is labelled Unknown until someone is enrolled.
2. In Enrolment, supply a name and 2–8 different photos of yourself. Use frontal views with one clear face per image. Each file must be a JPEG, PNG or WebP up to 10 MB and 16 megapixels. Check the new entry in Gallery.
3. Test a different photo. Point to the measured squared distance and the gallery cutoff. A larger distance gives Unknown. Low light, a profile or a small face may prevent detection.
4. Choose a short, upright browser-compatible MP4 or WebM. Select stride 2, 3 or 4 before analysis. The API decodes the clip once and returns timestamped results. The browser overlays them on the original clip. Use up to 80 MB, 120 seconds, 3,600 frames and 4,194,304 pixels per frame. Re-encode clips that rely on phone rotation metadata or unsupported codecs.
5. In Webcam, use a local browser, grant permission and start the camera. Stop it before changing stride. The server samples submitted frames and reuses prior boxes between analyses. Slow connections or CPU load can reduce displayed update speed. Video FPS counts decoded frames per elapsed processing time. Webcam FPS counts frames submitted per second.
6. Restart the app and confirm gallery persistence. Remove demo entries when finished. Store only people who consent. The unencrypted local database holds names, mean embeddings, photo counts and timestamps. The app does not retain uploaded photos or clips in the gallery. Keep the server on loopback and do not publish the database. This teaching prototype makes frequent errors and has no liveness checks.

## Reproduce the experiment

Use the activated project environment from the repository root. Run the commands in order in a separate working copy. Retraining replaces the checkpoints. A new encoder fingerprint isolates old gallery entries. Restart the server after changing checkpoints.

```bash
python prepare.py
python train.py
python extend.py
python calibrate.py
python test_model.py
python -m unittest discover -s tests -v
```

To use your own photo pair, run `python test_model.py --verify first.jpg second.jpg`. Use one frontal face per image. The command uses the frozen verification cutoff and needs no dataset. Tests without LFW skip only the real-photo gallery check. Run 01 or prepare.py first for all six checks.

The automatic download uses the [LFW Deep-funneled mirror](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset). If the mirror asks for sign-in, download the same original ZIP into data/lfw.zip and rerun preparation. The archive hash in prepare.py guards against a changed file. The preprocessed cache is about 67 MB. Fixed seed 2026 controls identity splits, balanced batches, pair selection and gallery trials. Floating-point differences between libraries and devices can change training outcomes.

## Protocol and measured results

We used 13,233 images of 5,749 people. The frequency-stratified split assigns 4,024 identities to training and 575 each to validation, calibration and test. Only 1,176 training identities have two or more photos. Singletons cannot supply genuine pairs. Every batch draws 32 identities with two distinct images each. Each ordered positive pair has 62 possible negatives. The central 120 × 120 region of aligned LFW images is resized to 40 × 40 RGB. Live images use detector crops. Both routes standardize intensities per image.

Following Schroff, Kalenichenko and Philbin, *FaceNet: A Unified Embedding for Face Recognition and Clustering*, CVPR 2015, sections 3.1–3.3, we use a shared CNN, L2 normalization and the mean hinge loss max(0, positive squared distance − negative squared distance + 0.2). The custom 283,680-parameter model includes a small three-branch convolution block and a 128-dimensional projection. It starts from random weights. OpenCV only locates faces. Training uses AdamW, cosine decay, gradient clipping and horizontal flips.

| Miner | Initial LR | Best epoch / run | Validation AUC | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| Easy control | 0.002 | 1 / 5 | 0.6470 | 0.1697 |
| Hard | 0.002 | 11 / 14 | 0.8740 | 0.0673 |
| Semi-hard | 0.002 | 14 / 14 | 0.8886 | 0.0724 |
| Semi-hard | 0.0007 | 14 / 14 | 0.8475 | 0.0840 |
| Semi-hard | 0.0014 | 30 / 32 | 0.9035 | 0.0517 |

Easy negatives have already cleared the margin, giving no learning signal. Hard negatives are tied with or closer than the positive. Semi-hard negatives are farther than the positive but inside the margin. Semi-hard led the equal-rate comparison, so the follow-up used a longer schedule. Validation AUC determined the final checkpoint. Calibration on 1,404 separate pairs maximized the difference between true-positive and false-positive rates.

**Held-out verification** used 699 genuine and 699 impostor pairs from 168 repeated test identities. A distance at most 1.555761 indicates a match. Accuracy was 80.40%, AUC 0.8826, precision 80.23%, recall 80.69% and F1 80.46%. There were 564 true accepts, 560 true rejects, 139 false accepts and 135 false rejects. The same-person mean distance was 1.0894 and the different-person mean was 1.9868. This is a custom split of LFW. It does not reproduce the original FaceNet benchmark.

![Validation curves](results/training.png)

![Verification results](results/verification.png)

**Open-set identification** uses nearest normalized centroids of two photos per person and a third photo as the probe. The gallery cutoff targets at most 10% stranger acceptance in calibration for each tested gallery size. Intermediate sizes use the next larger gallery's cutoff. Thirty repeated trials per size use 50 unknown probes each. For five people the held-out rank-1 rate was 79.33%. With rejection, 44.67% of known probes received the correct name, 4.00% got another name, 51.33% were rejected and 9.53% of strangers received a name. Larger galleries, webcam images and more than two enrolment photos can behave differently. Similarity is 100 × (1 − squared distance / 4), without a probabilistic interpretation.

## Troubleshooting and submission

- Server offline or port busy — close the other instance, check the terminal, then open the printed address. Use [API documentation](http://127.0.0.1:8000/docs) for a terminal launch on port 8000.
- Camera blocked — allow access for localhost in the browser and Windows privacy settings. Close other camera apps and retry.
- No face — try a larger front-facing view. Unknown means the detector found a face but the gallery was empty or the closest entry exceeded the cutoff.
- Checkpoint mismatch — restore encoder.pt and config.json as a pair. To regenerate both, run the complete training and calibration sequence.
- Tailwind utilities are precompiled. For changes to utilities, run `npx tailwindcss@3.4.17 -i frontend/css/input.css -o frontend/vendor/utilities.css --minify` from the project root.
- The repository name required by the brief is facial-recognition-project. Use your actual Git history. The submission ZIP excludes the dataset, the gallery, the virtual environment and Git internals. Submit the repository link separately and bring the printed self-evaluation form.
