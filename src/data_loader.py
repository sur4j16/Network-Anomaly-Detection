import numpy as np
import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label"
]

ATTACK_CATEGORIES = {
    "normal": "normal",
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "mailbomb": "dos", "apache2": "dos",
    "processtable": "dos", "udpstorm": "dos",
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "satan": "probe", "mscan": "probe", "saint": "probe",
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l", "multihop": "r2l",
    "phf": "r2l", "spy": "r2l", "warezclient": "r2l", "warezmaster": "r2l",
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r", "rootkit": "u2r",
    "httptunnel": "u2r", "ps": "u2r", "sqlattack": "u2r", "xterm": "u2r",
}


class NetworkDataLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def load_kdd99(self, filepath: str = None) -> pd.DataFrame:
        """Load KDD Cup 99 dataset. Falls back to synthetic data if file not found."""
        if filepath and os.path.exists(filepath):
            logger.info(f"Loading KDD99 from {filepath}")
            df = pd.read_csv(filepath, names=KDD_COLUMNS)
            df["label"] = df["label"].str.rstrip(".")
            df["attack_category"] = df["label"].map(
                lambda x: ATTACK_CATEGORIES.get(x, "unknown")
            )
            df["is_anomaly"] = (df["label"] != "normal").astype(int)
            logger.info(f"Loaded {len(df)} records. Anomaly rate: {df['is_anomaly'].mean():.2%}")
            return df
        else:
            logger.warning("KDD99 file not found. Generating synthetic dataset.")
            return self.generate_synthetic_data()

    def generate_synthetic_data(self, n_samples: int = 50000, anomaly_ratio: float = 0.2) -> pd.DataFrame:
        """Generate synthetic traffic."""
        np.random.seed(42)
        n_normal = int(n_samples * (1 - anomaly_ratio))
        n_anomaly = n_samples - n_normal

        logger.info(f"Generating {n_normal} normal + {n_anomaly} anomaly samples")

        # Normal traffic features
        normal = pd.DataFrame({
            "duration": np.random.exponential(0.5, n_normal),
            "protocol_type": np.random.choice([0, 1, 2], n_normal, p=[0.6, 0.3, 0.1]),
            "service": np.random.choice(range(10), n_normal),
            "flag": np.random.choice(range(5), n_normal, p=[0.7, 0.1, 0.1, 0.05, 0.05]),
            "src_bytes": np.random.lognormal(6, 1.5, n_normal).astype(int),
            "dst_bytes": np.random.lognormal(7, 1.5, n_normal).astype(int),
            "land": np.random.choice([0, 1], n_normal, p=[0.999, 0.001]),
            "wrong_fragment": np.random.choice([0, 1, 2], n_normal, p=[0.98, 0.015, 0.005]),
            "urgent": np.zeros(n_normal, dtype=int),
            "hot": np.random.poisson(0.3, n_normal),
            "num_failed_logins": np.random.choice([0, 1, 2], n_normal, p=[0.97, 0.02, 0.01]),
            "logged_in": np.random.choice([0, 1], n_normal, p=[0.3, 0.7]),
            "count": np.random.randint(1, 512, n_normal),
            "srv_count": np.random.randint(1, 512, n_normal),
            "serror_rate": np.random.beta(1, 9, n_normal),
            "rerror_rate": np.random.beta(1, 9, n_normal),
            "same_srv_rate": np.random.beta(8, 2, n_normal),
            "diff_srv_rate": np.random.beta(1, 8, n_normal),
            "dst_host_count": np.random.randint(1, 256, n_normal),
            "dst_host_srv_count": np.random.randint(1, 256, n_normal),
            "dst_host_same_srv_rate": np.random.beta(7, 2, n_normal),
            "dst_host_serror_rate": np.random.beta(1, 9, n_normal),
            "is_anomaly": np.zeros(n_normal, dtype=int),
            "attack_category": ["normal"] * n_normal,
        })

        # Attack traffic (DoS, Probe, R2L, U2R patterns)
        attack_types = np.random.choice(
            ["dos", "probe", "r2l", "u2r"],
            n_anomaly, p=[0.5, 0.3, 0.15, 0.05]
        )

        dos_mask = attack_types == "dos"
        probe_mask = attack_types == "probe"
        r2l_mask = attack_types == "r2l"
        u2r_mask = attack_types == "u2r"

        anomaly = pd.DataFrame({
            "duration": np.where(dos_mask, np.random.exponential(0.1, n_anomaly),
                        np.where(probe_mask, np.random.exponential(5, n_anomaly),
                                 np.random.exponential(2, n_anomaly))),
            "protocol_type": np.random.choice([0, 1, 2], n_anomaly, p=[0.3, 0.4, 0.3]),
            "service": np.random.choice(range(10), n_anomaly),
            "flag": np.random.choice(range(5), n_anomaly, p=[0.2, 0.3, 0.3, 0.1, 0.1]),
            "src_bytes": np.where(dos_mask, np.random.lognormal(2, 0.5, n_anomaly),
                                  np.random.lognormal(5, 2, n_anomaly)).astype(int),
            "dst_bytes": np.where(dos_mask, np.zeros(n_anomaly),
                                  np.random.lognormal(6, 2, n_anomaly)).astype(int),
            "land": np.random.choice([0, 1], n_anomaly, p=[0.95, 0.05]),
            "wrong_fragment": np.random.choice([0, 1, 2, 3], n_anomaly, p=[0.7, 0.1, 0.1, 0.1]),
            "urgent": np.random.choice([0, 1], n_anomaly, p=[0.9, 0.1]),
            "hot": np.random.poisson(2, n_anomaly),
            "num_failed_logins": np.where(r2l_mask | u2r_mask,
                                          np.random.randint(1, 10, n_anomaly),
                                          np.zeros(n_anomaly, dtype=int)),
            "logged_in": np.random.choice([0, 1], n_anomaly, p=[0.6, 0.4]),
            "count": np.where(dos_mask, np.random.randint(400, 512, n_anomaly),
                              np.random.randint(1, 100, n_anomaly)),
            "srv_count": np.where(dos_mask, np.random.randint(400, 512, n_anomaly),
                                  np.random.randint(1, 50, n_anomaly)),
            "serror_rate": np.where(dos_mask, np.random.beta(8, 2, n_anomaly),
                                    np.random.beta(2, 5, n_anomaly)),
            "rerror_rate": np.random.beta(3, 5, n_anomaly),
            "same_srv_rate": np.where(dos_mask, np.random.beta(9, 1, n_anomaly),
                                      np.random.beta(2, 5, n_anomaly)),
            "diff_srv_rate": np.where(probe_mask, np.random.beta(7, 2, n_anomaly),
                                      np.random.beta(2, 5, n_anomaly)),
            "dst_host_count": np.random.randint(1, 256, n_anomaly),
            "dst_host_srv_count": np.random.randint(1, 256, n_anomaly),
            "dst_host_same_srv_rate": np.random.beta(3, 5, n_anomaly),
            "dst_host_serror_rate": np.where(dos_mask, np.random.beta(8, 2, n_anomaly),
                                              np.random.beta(1, 8, n_anomaly)),
            "is_anomaly": np.ones(n_anomaly, dtype=int),
            "attack_category": attack_types,
        })

        df = pd.concat([normal, anomaly], ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        save_path = os.path.join(self.data_dir, "synthetic_network_traffic.csv")
        df.to_csv(save_path, index=False)
        logger.info(f"Synthetic dataset saved to {save_path}")
        logger.info(f"Shape: {df.shape} | Anomaly rate: {df['is_anomaly'].mean():.2%}")
        return df


    def load_cicids(self, filepath: str) -> pd.DataFrame:
        """
        Load CICIDS 2017 dataset.
        Download from: https://www.unb.ca/cic/datasets/ids-2017.html
        Pass either a single CSV file or a folder containing multiple day CSVs.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"CICIDS file/folder not found: {filepath}")

        if os.path.isdir(filepath):
            csv_files = [f for f in os.listdir(filepath) if f.endswith(".csv")]
            if not csv_files:
                raise ValueError(f"No CSV files found in {filepath}")
            logger.info(f"Loading {len(csv_files)} CICIDS files from {filepath}")
            dfs = []
            for fname in sorted(csv_files):
                try:
                    dfs.append(pd.read_csv(os.path.join(filepath, fname), low_memory=False))
                    logger.info(f"  Loaded {fname}")
                except Exception as e:
                    logger.warning(f"  Skipping {fname}: {e}")
            df = pd.concat(dfs, ignore_index=True)
        else:
            df = pd.read_csv(filepath, low_memory=False)

        # CICIDS column names vary — strip and lowercase everything
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

        label_col = next((c for c in df.columns if "label" in c.lower()), None)
        if label_col is None:
            raise ValueError("Could not find a label column in CICIDS data")

        df = df.rename(columns={label_col: "raw_label"})
        df["raw_label"] = df["raw_label"].str.strip().str.upper()

        cicids_category_map = {
            "BENIGN": "normal",
            "DOS HULK": "dos",          "DOS GOLDENEYE": "dos",
            "DOS SLOWLORIS": "dos",     "DOS SLOWHTTPTEST": "dos",
            "HEARTBLEED": "dos",        "DDOS": "dos",
            "PORTSCAN": "probe",        "BOT": "probe",
            "INFILTRATION": "r2l",
            "FTP-PATATOR": "r2l",       "SSH-PATATOR": "r2l",
            "WEB ATTACK - BRUTE FORCE": "r2l",
            "WEB ATTACK - XSS": "r2l",
            "WEB ATTACK - SQL INJECTION": "r2l",
        }
        df["attack_category"] = df["raw_label"].map(
            lambda x: cicids_category_map.get(x, "unknown")
        )
        df["is_anomaly"] = (df["raw_label"] != "BENIGN").astype(int)

        # Map CICIDS column names to the feature names our pipeline expects
        cicids_rename = {
            "flow_duration":                    "duration",
            "total_fwd_packets":                "count",
            "total_length_of_fwd_packets":      "src_bytes",
            "total_length_of_bwd_packets":      "dst_bytes",
            "fwd_packet_length_mean":           "hot",
            "syn_flag_count":                   "urgent",
            "fin_flag_count":                   "land",
            "rst_flag_count":                   "wrong_fragment",
            "fwd_iat_mean":                     "srv_count",
            "flow_iat_mean":                    "dst_host_count",
            "flow_iat_std":                     "dst_host_srv_count",
            "bwd_packets/s":                    "serror_rate",
            "fwd_packets/s":                    "rerror_rate",
            "avg_fwd_segment_size":             "same_srv_rate",
            "avg_bwd_segment_size":             "diff_srv_rate",
        }
        df = df.rename(columns={k: v for k, v in cicids_rename.items() if k in df.columns})

        # Add any columns the pipeline expects that CICIDS doesn't have
        for col in ["protocol_type", "service", "flag", "num_failed_logins",
                    "logged_in", "srv_serror_rate", "srv_rerror_rate",
                    "srv_diff_host_rate", "dst_host_same_srv_rate", "dst_host_serror_rate"]:
            if col not in df.columns:
                df[col] = 0

        # CICIDS stores duration in microseconds — convert to seconds
        if "duration" in df.columns:
            df["duration"] = df["duration"] / 1_000_000

        # CICIDS is messy — drop inf and nan
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=["is_anomaly"]).reset_index(drop=True)

        logger.info(f"CICIDS loaded: {len(df):,} records | Anomaly rate: {df['is_anomaly'].mean():.2%}")
        logger.info(f"Categories:\n{df['attack_category'].value_counts().to_string()}")
        return df

    def load_dataset(self, source: str, filepath: str = None,
                     n_samples: int = 50000) -> pd.DataFrame:
        """Load dataset by source."""
        if source == "kdd99":
            return self.load_kdd99(filepath)
        elif source == "cicids":
            if not filepath:
                raise ValueError("filepath is required for CICIDS")
            return self.load_cicids(filepath)
        else:
            return self.generate_synthetic_data(n_samples=n_samples)


if __name__ == "__main__":
    loader = NetworkDataLoader()
    df = loader.generate_synthetic_data()
    print(df.head())
    print("\nClass distribution:")
    print(df["attack_category"].value_counts())

