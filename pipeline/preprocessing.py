import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

CAT_COLS_NOTEBOOK = ['state', 'source', 'referrer', 'provider', 'model_name']

class Preprocessor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.encoders = {}

    def _drop_cols(self, df):
        drops = self.cfg.get("drop_columns", [])
        return df.drop(columns=[c for c in drops if c in df.columns], errors="ignore")

    def _fill_small_na(self, df):
        if 'provider' in df.columns:
            df['provider'] = df['provider'].fillna('Unknown')
        if 'referrer' in df.columns:
            df['referrer'] = df['referrer'].fillna('Unknown')
        if 'city_id' in df.columns and df['city_id'].isna().any():
            df['city_id'] = df['city_id'].fillna(df['city_id'].mode()[0])
        if 'slot_id' in df.columns and df['slot_id'].isna().any():
            df['slot_id'] = df['slot_id'].fillna(df['slot_id'].mode()[0])
        return df

    def _datetime_feats(self, df):
        if 'sq_created_date' in df.columns:
            df['sq_created_date'] = pd.to_datetime(df['sq_created_date'], errors='coerce')
        if 'original_pickup_date' in df.columns:
            df['original_pickup_date'] = pd.to_datetime(df['original_pickup_date'], errors='coerce')

        if 'sq_created_date' in df.columns:
            df['sq_created_dayofweek'] = df['sq_created_date'].dt.dayofweek
            df['sq_created_hour'] = df['sq_created_date'].dt.hour
        if 'original_pickup_date' in df.columns:
            df['pickup_dayofweek'] = df['original_pickup_date'].dt.dayofweek
            df['pickup_hour'] = df['original_pickup_date'].dt.hour

        if {'sq_created_date','original_pickup_date'}.issubset(df.columns):
            df['gap_hours'] = (df['original_pickup_date'] - df['sq_created_date']).dt.total_seconds() / 3600
            df['gap_hours'] = df['gap_hours'].fillna(0)

            # notebook dropped rows with broken datetimes
            df = df.dropna(subset=['sq_created_date','original_pickup_date'])

        # drop the raw datetime columns (as per notebook)
        for col in ['sq_created_date','original_pickup_date']:
            if col in df.columns:
                df = df.drop(columns=[col])

        return df

    def _derived_feats(self, df):
        if {'mrp','final_quote'}.issubset(df.columns):
            df['quote_to_mrp'] = df['final_quote'] / (df['mrp'] + 1e-5)
        return df

    def _encode_cats_fit(self, df):
        for col in CAT_COLS_NOTEBOOK:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
        return df

    def _encode_cats_transform(self, df):
        for col, le in self.encoders.items():
            if col in df.columns:
                vals = df[col].astype(str)
                unseen = ~vals.isin(le.classes_)
                if unseen.any():
                    le.classes_ = list(le.classes_) + ['<UNK>']
                    vals = vals.where(~unseen, '<UNK>')
                df[col] = le.transform(vals)
        return df

    def _drop_pincode(self, df):
        if 'pincode' in df.columns:
            df = df.drop(columns=['pincode'])
        return df

    def fit_transform(self, df, target):
        df = self._drop_cols(df.copy())
        df = self._fill_small_na(df)
        df = self._datetime_feats(df)
        df = self._derived_feats(df)
        df = self._encode_cats_fit(df)
        df = self._drop_pincode(df)

        X = df.drop(columns=[target])
        y = df[target].astype(int)
        self.feature_columns_ = X.columns.tolist()
        return X, y

    def transform(self, df):
        df = self._drop_cols(df.copy())
        df = self._fill_small_na(df)
        df = self._datetime_feats(df)
        df = self._derived_feats(df)
        df = self._encode_cats_transform(df)
        df = self._drop_pincode(df)

        # align to training columns
        for c in self.feature_columns_:
            if c not in df.columns:
                df[c] = 0
        return df[self.feature_columns_]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({
                "cfg": self.cfg,
                "encoders": self.encoders,
                "feature_columns_": getattr(self, "feature_columns_", None)
            }, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        pp = Preprocessor(obj["cfg"])
        pp.encoders = obj["encoders"]
        pp.feature_columns_ = obj["feature_columns_"]
        return pp
