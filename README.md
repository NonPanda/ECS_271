# ECS 271 ASL Recognition

## Running it

```
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Training the ASL Alphabet classifier

Download and extract the [ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) so `backend/data/asl-alphabet` contains its `asl_alphabet_train` and `asl_alphabet_test` folders. Review the dataset license before redistributing the trained model.

From `backend`, run:

```
python train_asl_alphabet.py
```

The script fine-tunes the existing ResNet18 checkpoint with horizontal-flip augmentation for opposite-hand signing, reserves 15% of the training images for validation, evaluates both the separate and mirrored dataset test images, and saves the best checkpoint as `asl_alphabet_resnet18.pth`. The provided test set has only 28 images, so its scores are limited checks rather than reliable estimates of webcam accuracy.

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
