import pickle


class Config:
    """Base config."""

    SECRET_KEY = "super_secret_cycling_key_123"
    STATIC_FOLDER = "static"
    TEMPLATES_FOLDER = "templates"


class DevelopmentConfig(Config):
    FLASK_ENV = "development"
    DEBUG = True
    TESTING = True

    # --- 1. Load Models ---
    try:
        CATEGORY_MODEL = pickle.load(open("models/category_model.pkl", "rb"))
        print("Category Model loaded successfully")
    except FileNotFoundError:
        CATEGORY_MODEL = None

    try:
        phenotype_package = pickle.load(open("models/phenotype_model.pkl", "rb"))
        PHENOTYPE_MODEL = phenotype_package["model"]
        PHENOTYPE_SCALER = phenotype_package["scaler"]
        PHENOTYPE_LABEL_MAP = phenotype_package["label_map"]
        print("Phenotype Model loaded successfully")
    except FileNotFoundError:
        PHENOTYPE_MODEL = None
        PHENOTYPE_SCALER = None
        PHENOTYPE_LABEL_MAP = None

    try:
        RANKER_DF = pickle.load(open("models/ranker_data.pkl", "rb"))
        print("Ranker Data loaded successfully")
    except FileNotFoundError:
        RANKER_DF = None

    try:
        DIFFICULTY_MODEL = pickle.load(open("models/difficulty_model.pkl", "rb"))
        print("Difficulty Model loaded successfully")
    except FileNotFoundError:
        DIFFICULTY_MODEL = None
