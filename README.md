# ECS 271 ASL Recognition

## Running it

```
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Training

Download and extract the [ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) into `backend/data/asl-alphabet`. The class folders should be under `asl_alphabet_train/asl_alphabet_train/`, and the test images under `asl_alphabet_test/asl_alphabet_test/`. Keep `backend/resnet18_asl_bundle_fp16.pth`; the training script uses it to initialize the model. Review the dataset license before redistributing the trained model.

From `backend`, run:

```bash
python train_asl_alphabet.py
```

This fine-tunes ResNet18 and saves the best model as `backend/asl_alphabet_resnet18.pth`, along with training curves, a metrics CSV, and test plots. The Kaggle test set is small, so its scores may not reflect real-world camera accuracy.

## Using image, video, and camera predictions

Images add one prediction to the letter stack. Video uploads show a timestamped prediction for each sampled frame at one-second intervals; the live camera is sampled once per second as well. A held sign is added once until the hand disappears, a `NOTHING` result occurs, or the predicted letter changes. `SPACE` inserts a space, `DELETE` removes the last character, and the Clear Stack button resets the text. This is still frame-by-frame static-sign classification, not word or motion-sign recognition.

## Starting the app

From `backend`, run:

```
python main.py
```

Then go to http://127.0.0.1:5000/ in your browser. Don't open index.html directly, the page has to be loaded from the server or it can't reach the backend.

You only need to make the venv and install once. After that just activate it and run `python main.py`.

If port 5000 is taken, use another port:

```
PORT=5001 python main.py
```

and go to http://127.0.0.1:5001/ instead.
