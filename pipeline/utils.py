def get_model_handler(model_name: str):
    if model_name == "xgboost":
        from .handlers.xgboost_handler import XGBoostHandler
        return XGBoostHandler
    elif model_name == "random_forest":
        from .handlers.random_forest_handler import RandomForestHandler
        return RandomForestHandler
    elif model_name == "lightgbm":
        from .handlers.lightgbm_handler import LightGBMHandler
        return LightGBMHandler
    else:
        raise ValueError(f"Unsupported model type: {model_name}")
