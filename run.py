from app import app


if __name__ == "__main__":
    print("CareCam AI running at http://127.0.0.1:5000")
    app.run(debug=True, threaded=True, use_reloader=False)
