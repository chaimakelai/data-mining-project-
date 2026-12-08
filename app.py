from flask import Flask
from modules.knn_nb_routes import knn_nb_bp

app = Flask(__name__)
app.register_blueprint(knn_nb_bp)

if __name__ == "__main__":
    app.run(debug=True)
