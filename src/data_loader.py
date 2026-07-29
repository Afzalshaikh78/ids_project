"""
NSL-KDD data loading utilities.
NSL-KDD is a refined version of the classic KDD'99 IDS benchmark. Its key
property for this project: the official TEST set contains several attack
categories that never appear in the TRAIN set. That makes it a natural,
widely-used stand-in for "unseen / zero-day attack" evaluation -- we can
measure how well a model generalizes to attack patterns it never trained on.
"""
import pandas as pd
import numpy as np

COLUMNS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty",
]

# Mapping from the ~39 fine-grained attack labels to 5 top-level categories,
# the standard grouping used in NSL-KDD literature.
ATTACK_CATEGORY = {
    "normal": "normal",
    # DoS
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos", "smurf": "dos",
    "teardrop": "dos", "mailbomb": "dos", "processtable": "dos", "udpstorm": "dos",
    "apache2": "dos", "worm": "dos",
    # Probe
    "satan": "probe", "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "mscan": "probe", "saint": "probe",
    # R2L (remote to local)
    "guess_passwd": "r2l", "ftp_write": "r2l", "imap": "r2l", "phf": "r2l",
    "multihop": "r2l", "warezmaster": "r2l", "warezclient": "r2l", "spy": "r2l",
    "xlock": "r2l", "xsnoop": "r2l", "snmpguess": "r2l", "snmpgetattack": "r2l",
    "httptunnel": "r2l", "sendmail": "r2l", "named": "r2l",
    # U2R (user to root)
    "buffer_overflow": "u2r", "loadmodule": "u2r", "rootkit": "u2r",
    "perl": "u2r", "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}


def load_nslkdd(train_path, test_path):
    train = pd.read_csv(train_path, names=COLUMNS)
    test = pd.read_csv(test_path, names=COLUMNS)
    train = train.drop(columns=["difficulty"])
    test = test.drop(columns=["difficulty"])
    train["attack_category"] = train["label"].map(ATTACK_CATEGORY).fillna("unknown")
    test["attack_category"] = test["label"].map(ATTACK_CATEGORY).fillna("unknown")
    train["binary_label"] = (train["label"] != "normal").astype(int)
    test["binary_label"] = (test["label"] != "normal").astype(int)
    return train, test


if __name__ == "__main__":
    train, test = load_nslkdd(
        "/home/claude/ids_project/data/KDDTrain+.txt",
        "/home/claude/ids_project/data/KDDTest+.txt",
    )
    train_attacks = set(train.loc[train.label != "normal", "label"].unique())
    test_attacks = set(test.loc[test.label != "normal", "label"].unique())
    unseen = test_attacks - train_attacks
    print(f"Train shape: {train.shape}, Test shape: {test.shape}")
    print(f"Distinct attack types in TRAIN: {len(train_attacks)}")
    print(f"Distinct attack types in TEST:  {len(test_attacks)}")
    print(f"Attack types in TEST but NEVER seen in TRAIN (true zero-day set): {len(unseen)}")
    print(sorted(unseen))
    print("\nTrain label distribution:")
    print(train.attack_category.value_counts())
    print("\nTest label distribution:")
    print(test.attack_category.value_counts())
