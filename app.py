import os

from flask import Flask

from modules.knn_nb_routes import knn_nb_bp
from modules.main_routes import main_bp

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "data-mining-usthb-2026-secret")

app.register_blueprint(main_bp)
app.register_blueprint(knn_nb_bp)

if __name__ == "__main__":
    app.run(debug=True)
