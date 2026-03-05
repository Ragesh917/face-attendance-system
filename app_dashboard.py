from flask import Flask,render_template,jsonify
from db import init_db,get_today

app = Flask(__name__)

init_db()

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/today")
def today():

    rows = get_today()

    data = []

    for r in rows:

        data.append({
            "day":r[0],
            "time":r[1],
            "name":r[2],
            "status":r[3]
        })

    return jsonify(data)


if __name__=="__main__":
    app.run(port=5001,debug=True)