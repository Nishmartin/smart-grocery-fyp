"""
mba_analysis.py

Robust Market-Basket Analysis (Apriori + association_rules) pipeline with cleaning.

- Produces cleaned association_rules.csv where antecedents/consequents are plain, human-readable product names.
- Produces chunked backup files for very large rule sets.
- Automatically maps numeric product IDs -> names using datasets/products.csv if needed.

Configurable params are at the top.

Requirements:
  pip install pandas mlxtend matplotlib networkx
"""

import os
import sys
import math
import json
import ast
import re
import textwrap
from datetime import datetime

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import networkx as nx

# ---------------- CONFIG ----------------
TRANSACTION_MATRIX = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/mba_encoded_top500_matrix.csv"   # one-hot matrix (rows=transactions, cols=product_name or product_id)
PRODUCTS_PATH = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/products.csv"                # product_id -> product_name (used only if rules contain numeric ids)
OUTPUT_DIR = "outputs/mba"
MIN_SUPPORT = 0.01
METRIC = "lift"
MIN_THRESHOLD = 1.2
CHUNK_ROWS = 200000            # rows per chunked export for rules
SAVE_NETWORK = True
ONLY_CLEAN_EXISTING = False    # If True, will not run apriori; will clean any existing association_rules_chunked.csv file(s)
# ----------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

USE_CHUNKS = True              # set True if order_products files are huge and memory is limited
CHUNK_SIZE = 50000


def safe_print(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()

# --- helpers to parse antecedent/consequent representations ---
def parse_itemset_string(s):
    """
    Convert many possible representations of itemsets into a python set of strings.
    Handles:
      - "frozenset({'Banana', 'Apple'})"
      - "{'Banana','Apple'}"
      - "set(['Banana','Apple'])"
      - "['Banana','Apple']"
      - "Banana"  (single item)
      - numeric ids: "24852" or "frozenset({24852})" -> return strings "24852"
    """
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return set()
    if isinstance(s, (set, frozenset, list, tuple)):
        return set(map(str, s))
    if not isinstance(s, str):
        return {str(s)}

    s = s.strip()
    # Common python literal forms -> try ast.literal_eval
    try:
        # cleanup odd leading/trailing spaces
        val = ast.literal_eval(s)
        if isinstance(val, (set, frozenset, list, tuple)):
            return set(map(str, val))
        # if it's an int/str
        return {str(val)}
    except Exception:
        pass

    # remove "frozenset(" wrapper if present
    s2 = re.sub(r'^\s*frozenset\s*\(\s*', '', s, flags=re.I)
    s2 = re.sub(r'\)\s*$', '', s2).strip()

    # remove set()/list() wrappers
    s2 = re.sub(r'^\s*set\s*\(\s*', '', s2, flags=re.I)
    s2 = re.sub(r'^\s*list\s*\(\s*', '', s2, flags=re.I)
    s2 = re.sub(r'\)\s*$', '', s2).strip()

    # If looks like "{'A','B'}" or "['A','B']" remove brackets
    s2 = s2.strip()
    if s2.startswith('{') and s2.endswith('}'):
        s2 = s2[1:-1]
    if s2.startswith('[') and s2.endswith(']'):
        s2 = s2[1:-1]

    # Now split on commas — but guard commas inside quotes
    parts = []
    current = []
    in_quote = False
    quote_char = None
    for ch in s2:
        if ch in ("'", '"'):
            if not in_quote:
                in_quote = True
                quote_char = ch
                continue
            elif quote_char == ch:
                in_quote = False
                quote_char = None
                continue
        if ch == ',' and not in_quote:
            part = ''.join(current).strip()
            if part:
                parts.append(part)
            current = []
        else:
            current.append(ch)
    tail = ''.join(current).strip()
    if tail:
        parts.append(tail)

    cleaned = []
    for p in parts:
        p = p.strip()
        # strip quotes
        if (p.startswith("'") and p.endswith("'")) or (p.startswith('"') and p.endswith('"')):
            p = p[1:-1]
        p = p.strip()
        if p != '':
            cleaned.append(p)
    # Fallback: if cleaned empty but original had something, return original trimmed
    if not cleaned and s2:
        return {s2}
    return set(map(str, cleaned))

def map_ids_to_names(itemset, id_to_name):
    """
    itemset: set of strings that may be numeric ids or names.
    id_to_name: dict str(id) -> product_name
    returns set of product_name strings (mapped where possible), else original str id left.
    """
    out = set()
    for v in itemset:
        k = str(v).strip()
        if k in id_to_name:
            out.add(str(id_to_name[k]))
        else:
            # try numeric int form
            try:
                if str(int(float(k))) in id_to_name:
                    out.add(str(id_to_name[str(int(float(k))) ]))
                    continue
            except Exception:
                pass
            out.add(k)
    return out

# --- main pipeline ---
def run_apriori_and_rules(matrix_path=TRANSACTION_MATRIX, min_support=MIN_SUPPORT, metric=METRIC, min_threshold=MIN_THRESHOLD):
    safe_print("Loading transaction matrix:", matrix_path)
    if not os.path.exists(matrix_path):
        raise FileNotFoundError(matrix_path)
    # read full one-hot matrix (columns are items)
    df = pd.read_csv(matrix_path, index_col=0)
    safe_print("Transaction matrix shape:", df.shape)
    # ensure boolean/binary
    # Convert any non-zero values to 1
    df_bin = df.copy()
    # convert all to numeric then to 0/1
    for c in df_bin.columns:
        df_bin[c] = pd.to_numeric(df_bin[c], errors='coerce').fillna(0).astype(int)
        df_bin[c] = (df_bin[c] > 0).astype(int)
    safe_print("Running apriori (min_support=%s) ..." % min_support)
    frequent_itemsets = apriori(df_bin, min_support=min_support, use_colnames=True)
    frequent_itemsets = frequent_itemsets.sort_values('support', ascending=False).reset_index(drop=True)
    safe_print("Found frequent_itemsets:", len(frequent_itemsets))
    safe_print("Generating association rules (metric=%s, min_threshold=%s) ..." % (metric, min_threshold))
    rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
    rules = rules.sort_values(by=["lift","confidence","support"], ascending=[False,False,False]).reset_index(drop=True)
    safe_print("Generated rules:", len(rules))
    return frequent_itemsets, rules

def clean_and_save_rules(rules_df, products_path=PRODUCTS_PATH, out_dir=OUTPUT_DIR, chunk_rows=CHUNK_ROWS):
    """
    - parses antecedents/consequents into cleaned strings (single or comma-separated lists),
    - maps numeric ids to product names if products_path exists,
    - writes cleaned association_rules.csv and chunked backups.
    """
    safe_print("Cleaning association rules representation ...")
    rules = rules_df.copy()

    # Ensure antecedents/consequents columns exist
    if 'antecedents' not in rules.columns or 'consequents' not in rules.columns:
        raise ValueError("Rules DataFrame missing antecedents/consequents columns")

    # load product id->name mapping if available
    id_to_name = {}
    if os.path.exists(products_path):
        try:
            prod_df = pd.read_csv(products_path, dtype=str)
            if 'product_id' in prod_df.columns and ('product_name' in prod_df.columns or 'product' in prod_df.columns):
                name_col = 'product_name' if 'product_name' in prod_df.columns else 'product'
                id_to_name = {str(r['product_id']): r[name_col] for _, r in prod_df.iterrows()}
                safe_print("Loaded product mapping for", len(id_to_name), "ids.")
            else:
                safe_print("products.csv missing product_id/product_name columns - skipping id mapping.")
        except Exception as e:
            safe_print("Failed to load products.csv mapping:", e)

    # parse & clean
    parsed_ants = []
    parsed_cons = []
    for idx, r in rules.iterrows():
        a_raw = r['antecedents']
        c_raw = r['consequents']
        a_set = parse_itemset_string(a_raw)
        c_set = parse_itemset_string(c_raw)
        # attempt id->name mapping
        if id_to_name:
            a_set = map_ids_to_names(a_set, id_to_name)
            c_set = map_ids_to_names(c_set, id_to_name)
        # sort for deterministic order
        a_list = sorted(list(a_set))
        c_list = sorted(list(c_set))
        parsed_ants.append(a_list)
        parsed_cons.append(c_list)
    rules = rules.copy()
    rules['antecedents_parsed'] = parsed_ants
    rules['consequents_parsed'] = parsed_cons

    # create human-friendly string columns (single item -> name, multiple -> comma-separated)
    def to_human_string(lst):
        if not lst:
            return ""
        if len(lst) == 1:
            return lst[0]
        return ", ".join(lst)

    rules['antecedents_clean'] = rules['antecedents_parsed'].apply(to_human_string)
    rules['consequents_clean'] = rules['consequents_parsed'].apply(to_human_string)

    # choose columns to write
    out_cols = ['antecedents_clean','consequents_clean','antecedent_support','consequent_support',
                'support','confidence','lift']
    # add any of these if present in original
    for col in out_cols:
        if col not in rules.columns:
            # try alternate names: antecedent_support synonyms
            pass

    # ensure numeric columns exist
    for c in ['support','confidence','lift']:
        if c not in rules.columns:
            rules[c] = np.nan

    # final DataFrame to save
    save_df = rules.copy()
    # keep parsed lists as well (for programmatic use)
    save_df['antecedents_list'] = save_df['antecedents_parsed']
    save_df['consequents_list'] = save_df['consequents_parsed']
    # reorder columns for readability
    cols_first = ['antecedents_clean','consequents_clean','antecedents_list','consequents_list','support','confidence','lift']
    rest = [c for c in save_df.columns if c not in cols_first]
    save_df = save_df[cols_first + rest]

    # write full cleaned file
    outpath = os.path.join(out_dir, "association_rules.csv")
    safe_print("Saving cleaned association rules to:", outpath)
    save_df.to_csv(outpath, index=False)

    # also write chunked backups (split into multiple files)
    safe_print("Writing chunked backups (rows per file = %d) ..." % chunk_rows)
    total = len(save_df)
    if total == 0:
        safe_print("No rules to chunk.")
        return outpath
    parts = math.ceil(total / float(chunk_rows))
    base = os.path.join(out_dir, "association_rules_chunked_part_")
    for i in range(parts):
        start = i * chunk_rows
        end = min((i + 1) * chunk_rows, total)
        part_df = save_df.iloc[start:end]
        part_path = f"{base}{i+1}.csv"
        part_df.to_csv(part_path, index=False)
        safe_print(f" Wrote {part_path} rows {start}..{end-1}")
    safe_print("Chunked export complete. parts:", parts)
    return outpath

def make_network_visualization(rules_df, out_dir=OUTPUT_DIR, top_n=50):
    try:
        safe_print("Generating network visualization (top_n=%d) ..." % top_n)
        G = nx.DiGraph()
        # pick top rules by lift
        if 'lift' in rules_df.columns:
            top = rules_df.sort_values('lift', ascending=False).head(top_n)
        else:
            top = rules_df.head(top_n)
        for _, row in top.iterrows():
            ants = row.get('antecedents_parsed', []) or []
            cons = row.get('consequents_parsed', []) or []
            weight = float(row.get('lift', 1.0) or 1.0)
            conf = float(row.get('confidence', 0.0) or 0.0)
            for a in ants:
                for c in cons:
                    G.add_edge(str(a), str(c), weight=weight, confidence=conf)
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G, k=0.5, seed=42)
        weights = [G[u][v]['weight'] for u, v in G.edges()] if G.edges() else []
        nx.draw_networkx_nodes(G, pos, node_size=300)
        if G.edges():
            widths = [max(0.5, w / max(weights) * 4) for w in weights]
        else:
            widths = 1
        nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=12, width=widths)
        nx.draw_networkx_labels(G, pos, font_size=7)
        plt.title("Top association rules network (edge width ~ lift)")
        plt.axis('off')
        outpath = os.path.join(out_dir, "top_rules_network.png")
        plt.tight_layout()
        plt.savefig(outpath, dpi=200)
        plt.close()
        safe_print("Saved network visualization to", outpath)
    except Exception as e:
        safe_print("Network visualization failed:", e)

def clean_existing_chunked_rules(path):
    """
    If you already have a chunky csv (association_rules_chunked.csv single file with messy frozenset strings),
    this helper loads it in chunks and runs the cleaning + id->name mapping to produce new cleaned files.
    """
    safe_print("Cleaning existing chunked rules file:", path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    # read in chunks and concatenate then clean
    frames = []
    for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS):
        frames.append(chunk)
    if not frames:
        safe_print("No chunks found in", path)
        return
    df = pd.concat(frames, ignore_index=True)
    safe_print("Loaded existing rules rows:", len(df))
    clean_and_save_rules(df)
    safe_print("Finished cleaning existing chunked file.")

def main():
    safe_print("=== MBA analysis (cleaning + export) ===")
    start = datetime.now()
    if ONLY_CLEAN_EXISTING:
        # try to find chunked files and clean them
        candidates = [os.path.join(OUTPUT_DIR, f) for f in os.listdir(OUTPUT_DIR) if f.startswith("association_rules_chunked")]
        if not candidates:
            raise RuntimeError("ONLY_CLEAN_EXISTING=True but no association_rules_chunked files found in outputs/mba")
        for c in candidates:
            clean_existing_chunked_rules(c)
        safe_print("Completed cleaning existing chunked files.")
        return

    fi, rules = run_apriori_and_rules(TRANSACTION_MATRIX, MIN_SUPPORT, METRIC, MIN_THRESHOLD)
    # save frequent_itemsets for reference
    fi_path = os.path.join(OUTPUT_DIR, "frequent_itemsets.csv")
    fi.to_csv(fi_path, index=False)
    safe_print("Saved frequent_itemsets to", fi_path)

    # Clean and save rules (maps ids->names if products.csv available)
    cleaned_path = clean_and_save_rules(rules, PRODUCTS_PATH, OUTPUT_DIR, CHUNK_ROWS)

    # optionally create network visualization
    if SAVE_NETWORK:
        make_network_visualization(rules, OUTPUT_DIR, top_n=60)

    elapsed = (datetime.now() - start).total_seconds()
    safe_print("Done. Cleaned rules saved to:", cleaned_path, f"(elapsed {elapsed:.1f}s)")

if __name__ == "__main__":
    main()
