# ECS 271 ASL Recognition

## Running it

```
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On Windows, activate with `.venv\Scripts\activate` instead.

Then go to http://127.0.0.1:5000/ in your browser. Don't open index.html directly, the page has to be loaded from the server or it can't reach the backend.

You only need to make the venv and install once. After that just activate it and run `python main.py`.

If port 5000 is taken, use another port:

```
PORT=5001 python main.py
```

and go to http://127.0.0.1:5001/ instead.
