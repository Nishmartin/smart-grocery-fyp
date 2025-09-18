import os
import ast
import math
import time
from datetime import datetime
from typing import Set, Dict, List

import numpy as np
import pandas as pd

# ------------------ CONFIG (edit these paths) ------------------
# <-- Set these file paths to match the project -->
# Path to cleaned association rules produced by mba_analysis.py
ASSOCIATION_RULES_PATH = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\AFEEF FYP PART1\outputs\mba\association_rules.csv"

# Path to daily aggregated file produced earlier (daily_agg.csv)
DAILY_AGG_PATH = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\datasets\daily_agg.csv"

# Optional: product-level forecasts CSV created by your TS models.
# Expected columns: date (YYYY-MM-DD), product_name, forecast (numeric)
FORECASTS_PATH = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\AFEEF FYP PART1\outputs\ts\product_level_forecasts.csv"  # set to None or "" if not using

# Path to products mapping: product_id -> product_name (used for evaluation mapping)
PRODUCTS_CSV = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\datasets\products.csv"

# Very large file used only for chunked evaluation (do not load fully).
ORDER_PRODUCTS_PRIOR = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\datasets\order_products__prior.csv"

# Output directory for hybrid results
OUTPUT_DIR = r"outputs/hybrid"

# Hybrid algorithm params (tweak as needed)
TOP_K_TARGETS = 50       # number of top targets (by forecast or momentum) to generate recs for
TOP_K_RECS = 6           # number of recommendations per target
BETA = 1.2               # weight for rule strength
GAMMA = 0.3              # weight for popularity / recent_total
USE_FORECASTS = True     # prefer forecasts if available and coverage >= MIN_FORECAST_COVERAGE
MIN_FORECAST_COVERAGE = 0.15  # minimal fraction of products covered by forecasts to use them
MOMENTUM_RECENT_DAYS = 7
MOMENTUM_PAST_DAYS = 28

# Evaluation / memory settings
PRECISION_AT_K_EVAL = True
K_FOR_PRECISION = 5
CHUNK_SIZE = 150_000     # number of rows per chunk when reading order_products__prior
# ---------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------- Utility helpers -------------------------
def safe_print(*args, **kwargs):
    print(*args, **kwargs)
    import sys
    sys.stdout.flush()


def parse_set_like(s) -> Set[str]:
    """
    Parse a variety of set/list string formats into a Python set of strings.
    Handles:
      - "frozenset({'Banana'})"
      - "['Banana']"
      - "{'Banana','Apple'}"
      - "Banana"
    """
    if pd.isna(s):
        return set()
    if isinstance(s, (set, list, tuple, frozenset)):
        return set(map(str, s))
    if not isinstance(s, str):
        return {str(s)}
    s = s.strip()
    # try ast.literal_eval for Python literals
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple, set, frozenset)):
            return set(map(str, val))
        return {str(val)}
    except Exception:
        pass
    # remove leading frozenset( ) etc
    s2 = s
    for prefix in ("frozenset(", "set(", "list("):
        if s2.lower().startswith(prefix):
            s2 = s2[len(prefix):]
            if s2.endswith(")"):
                s2 = s2[:-1]
    # strip braces/brackets
    s2 = s2.strip()
    if s2.startswith("{") and s2.endswith("}"):
        s2 = s2[1:-1]
    if s2.startswith("[") and s2.endswith("]"):
        s2 = s2[1:-1]
    # split by comma that are not inside quotes
    parts = []
    cur = []
    inq = False
    qchar = None
    for ch in s2:
        if ch in ("'", '"'):
            if not inq:
                inq = True
                qchar = ch
                continue
            elif qchar == ch:
                inq = False
                qchar = None
                continue
        if ch == "," and not inq:
            part = ''.join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    tail = ''.join(cur).strip()
    if tail:
        parts.append(tail)
    cleaned = []
    for p in parts:
        p = p.strip()
        if (p.startswith("'") and p.endswith("'")) or (p.startswith('"') and p.endswith('"')):
            p = p[1:-1]
        if p:
            cleaned.append(p)
    if not cleaned and s2:
        return {s2}
    return set(map(str, cleaned))


# ------------------- Load cleaned association rules --------------
def load_rules(path=ASSOCIATION_RULES_PATH):
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Association rules file not found at: {path}")
    safe_print("Loading association rules:", path)
    # read only relevant columns to save memory
    usecols = None
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception:
        df = pd.read_csv(path, dtype=str, low_memory=False)
    # attempt to find cleaned columns
    if 'antecedents_clean' in df.columns and 'consequents_clean' in df.columns:
        # already cleaned -> use these
        df['antecedents_list'] = df['antecedents_clean'].apply(lambda x: parse_set_like(x) if not pd.isna(x) else set())
        df['consequents_list'] = df['consequents_clean'].apply(lambda x: parse_set_like(x) if not pd.isna(x) else set())
    else:
        # fallback: parse 'antecedents'/'consequents'
        if 'antecedents' in df.columns and 'consequents' in df.columns:
            df['antecedents_list'] = df['antecedents'].apply(parse_set_like)
            df['consequents_list'] = df['consequents'].apply(parse_set_like)
        else:
            raise ValueError("Rules file missing expected antecedents/consequents columns")
    # normalize numeric columns if present
    for c in ['support','confidence','lift']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0).astype('float32')
        else:
            df[c] = 0.0
    safe_print("Rules loaded. Rows:", len(df))
    return df


# ------------------- Load forecasts (optional) -------------------
def load_forecasts(path=FORECASTS_PATH):
    if not path:
        return None
    if not os.path.exists(path):
        safe_print("Forecasts file not found:", path)
        return None
    safe_print("Loading forecasts (product-level):", path)
    df = pd.read_csv(path, parse_dates=['date'], low_memory=False)
    # standardize column names
    if 'product_name' not in df.columns or 'forecast' not in df.columns:
        raise ValueError("Forecasts CSV must contain 'product_name' and 'forecast' columns")
    df['product_name'] = df['product_name'].astype(str)
    df['forecast'] = pd.to_numeric(df['forecast'], errors='coerce').fillna(0.0).astype('float32')
    return df


# ------------------- Momentum fallback from daily_agg -------------
def compute_momentum_daily(daily_agg_path=DAILY_AGG_PATH,
                           recent_days=MOMENTUM_RECENT_DAYS,
                           past_days=MOMENTUM_PAST_DAYS):
    if not os.path.exists(daily_agg_path):
        raise FileNotFoundError("daily_agg not found: " + daily_agg_path)
    safe_print("Loading daily_agg (for momentum)...", daily_agg_path)
    df = pd.read_csv(daily_agg_path, usecols=['date','product_name','daily_quantity'], parse_dates=['date'], low_memory=False)
    df['product_name'] = df['product_name'].astype(str)
    df['daily_quantity'] = pd.to_numeric(df['daily_quantity'], errors='coerce').fillna(0.0).astype('float32')
    last_date = df['date'].max()
    recent_start = last_date - pd.Timedelta(days=recent_days-1)
    past_start = recent_start - pd.Timedelta(days=past_days)
    recent = df[df['date'] >= recent_start].groupby('product_name', observed=True)['daily_quantity'].mean().rename('recent_avg')
    past = df[(df['date'] >= past_start) & (df['date'] < recent_start)].groupby('product_name', observed=True)['daily_quantity'].mean().rename('past_avg')
    recent_total = df[df['date'] >= recent_start].groupby('product_name', observed=True)['daily_quantity'].sum().rename('recent_total')
    merged = pd.concat([recent, past, recent_total], axis=1).fillna(0.0)
    merged['momentum'] = (merged['recent_avg'] + 1e-9) / (merged['past_avg'] + 1e-9)
    merged = merged.reset_index().rename(columns={'index':'product_name'} if 'index' in merged.columns else {})
    merged = merged.rename(columns={'recent_total':'recent_total', 'momentum':'demand_score'})
    merged = merged[['product_name','demand_score','recent_total']]
    safe_print("Computed momentum for", len(merged), "products.")
    return merged, last_date


# ----------------- Build recommendation list --------------------
def normalize_series_col(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or (mx - mn) < 1e-12:
        return pd.Series([0.0]*len(s), index=s.index)
    return (s - mn) / (mx - mn)


def build_recommendations_from_rules(rules_df: pd.DataFrame,
                                    demand_df: pd.DataFrame,
                                    top_k_targets: int = TOP_K_TARGETS,
                                    top_k_recs: int = TOP_K_RECS,
                                    beta: float = BETA,
                                    gamma: float = GAMMA) -> pd.DataFrame:
    """
    rules_df must contain 'antecedents_list' (set), 'consequents_list' (set), 'confidence', 'lift'
    demand_df must contain 'product_name', 'demand_score', and optional 'recent_total'
    """
    safe_print("Preparing recommendations (targets: top", top_k_targets, ") ...")
    # Build mapping antecedent -> list of consequents with aggregated rule_score
    mapping = {}
    for _, r in rules_df.iterrows():
        ants = r['antecedents_list'] or set()
        cons = r['consequents_list'] or set()
        score = float(r.get('confidence', 0.0)) * float(r.get('lift', 0.0))
        conf = float(r.get('confidence', 0.0))
        lift = float(r.get('lift', 0.0))
        for a in ants:
            for c in cons:
                mapping.setdefault(str(a), []).append({'consequent': str(c), 'score': score, 'confidence': conf, 'lift': lift})

    # prepare demand df sorted by demand_score descending
    demand_df = demand_df.copy()
    demand_df['demand_score'] = pd.to_numeric(demand_df['demand_score'], errors='coerce').fillna(0.0)
    if 'recent_total' in demand_df.columns:
        demand_df['recent_total'] = pd.to_numeric(demand_df['recent_total'], errors='coerce').fillna(0.0)
    else:
        demand_df['recent_total'] = 0.0
    demand_df = demand_df.sort_values('demand_score', ascending=False).reset_index(drop=True)
    top_targets_df = demand_df.head(top_k_targets)
    # normalize demand/popularity
    top_targets_df['demand_norm'] = normalize_series_col(top_targets_df['demand_score'])
    top_targets_df['pop_norm'] = normalize_series_col(top_targets_df['recent_total'])

    rows = []
    for _, t in top_targets_df.iterrows():
        product = str(t['product_name'])
        demand_norm = float(t['demand_norm'])
        pop_norm = float(t['pop_norm'])
        candidate_list = mapping.get(product, [])
        if not candidate_list:
            # no rules; output empty recs
            row = {'target': product, 'demand_score': float(t['demand_score']), 'demand_norm': demand_norm, 'pop_norm': pop_norm}
            for i in range(top_k_recs):
                row[f"rec_{i+1}"] = ""
                row[f"rec_score_{i+1}"] = 0.0
                row[f"rec_confidence_{i+1}"] = 0.0
                row[f"rec_lift_{i+1}"] = 0.0
            rows.append(row)
            continue
        # aggregate by consequent
        agg = {}
        for c in candidate_list:
            key = c['consequent']
            if key not in agg:
                agg[key] = {'rule_score': 0.0, 'confidence_sum': 0.0, 'lift_sum': 0.0, 'count': 0}
            agg[key]['rule_score'] += c['score']
            agg[key]['confidence_sum'] += c['confidence']
            agg[key]['lift_sum'] += c['lift']
            agg[key]['count'] += 1
        recs = []
        for k,v in agg.items():
            recs.append({
                'consequent': k,
                'rule_score': v['rule_score'],
                'confidence': v['confidence_sum'] / v['count'],
                'lift': v['lift_sum'] / v['count']
            })
        recs_df = pd.DataFrame(recs)
        recs_df['rule_norm'] = normalize_series_col(recs_df['rule_score'])
        recs_df['rec_score'] = demand_norm * (1.0 + beta * recs_df['rule_norm']) * (1.0 + gamma * pop_norm)
        recs_df = recs_df.sort_values('rec_score', ascending=False).head(top_k_recs)
        out = {'target': product, 'demand_score': float(t['demand_score']), 'demand_norm': demand_norm, 'pop_norm': pop_norm}
        for i in range(top_k_recs):
            if i < len(recs_df):
                rr = recs_df.iloc[i]
                out[f"rec_{i+1}"] = rr['consequent']
                out[f"rec_score_{i+1}"] = float(rr['rec_score'])
                out[f"rec_confidence_{i+1}"] = float(rr['confidence'])
                out[f"rec_lift_{i+1}"] = float(rr['lift'])
            else:
                out[f"rec_{i+1}"] = ""
                out[f"rec_score_{i+1}"] = 0.0
                out[f"rec_confidence_{i+1}"] = 0.0
                out[f"rec_lift_{i+1}"] = 0.0
        rows.append(out)
    recs_df_out = pd.DataFrame(rows)
    safe_print("Built recommendations for", len(recs_df_out), "targets.")
    return recs_df_out


# ----------- Chunked Precision@K evaluation (memory efficient) -----------
def chunked_precision_at_k(recs_df: pd.DataFrame,
                           order_products_prior_path=ORDER_PRODUCTS_PRIOR,
                           products_csv=PRODUCTS_CSV,
                           k=K_FOR_PRECISION,
                           chunk_size=CHUNK_SIZE) -> pd.DataFrame:
    """
    Compute Precision@K using chunked reading of order_products__prior.csv.
    Approach:
      - Build set of 'relevant product names' = all targets + all recommended consequents.
      - Load products.csv mapping (product_id -> product_name).
      - Read order_products__prior.csv in chunks; keep only orders that mention any relevant product.
      - Build order -> set(product_name) for those orders only (should be much smaller).
      - For each target, compute avg precision@K across orders that contain the target.
    """
    if not os.path.exists(order_products_prior_path):
        safe_print("Order products prior file not found; skipping evaluation:", order_products_prior_path)
        return None
    if not os.path.exists(products_csv):
        safe_print("Products mapping not found; skipping evaluation:", products_csv)
        return None

    safe_print("Loading product id->name mapping from:", products_csv)
    prod_df = pd.read_csv(products_csv, dtype=str, low_memory=False)
    # flexible column names
    pid_col = 'product_id' if 'product_id' in prod_df.columns else prod_df.columns[0]
    pname_col = 'product_name' if 'product_name' in prod_df.columns else ( 'product' if 'product' in prod_df.columns else prod_df.columns[1] )
    id2name = dict(zip(prod_df[pid_col].astype(str), prod_df[pname_col].astype(str)))

    # Relevant product names (targets + recommended consequent names)
    relevant = set(recs_df['target'].astype(str).tolist())
    for i in range(TOP_K_RECS):
        relevant.update(recs_df[f"rec_{i+1}"].astype(str).unique().tolist())
    # remove empty strings
    relevant = set([r for r in relevant if r and str(r).strip()!=''])

    safe_print("Total relevant products for evaluation:", len(relevant))

    # order_id -> set(product_name) for orders that contain any relevant product
    order_items = {}
    usecols = ['order_id','product_id']
    safe_print("Reading order_products__prior in chunks (chunk_size=%d) ..." % chunk_size)
    for chunk in pd.read_csv(order_products_prior_path, usecols=usecols, chunksize=chunk_size, dtype=str):
        # map to product_name
        chunk['product_name'] = chunk['product_id'].map(id2name)
        # drop those with no mapping
        chunk = chunk.dropna(subset=['product_name'])
        # filter rows with relevant product_name
        chunk = chunk[chunk['product_name'].isin(relevant)]
        if chunk.empty:
            continue
        # aggregate per order
        for order_id, grp in chunk.groupby('order_id'):
            names = set(grp['product_name'].astype(str).tolist())
            if order_id in order_items:
                order_items[order_id].update(names)
            else:
                order_items[order_id] = names
    if not order_items:
        safe_print("No orders matched relevant products; evaluation skipped.")
        return None

    # invert to product -> list of order sets containing it
    product_orders = {}
    for order_id, pset in order_items.items():
        for p in pset:
            product_orders.setdefault(p, []).append(pset)

    results = []
    for _, row in recs_df.iterrows():
        target = row['target']
        recs = [row[f"rec_{i+1}"] for i in range(TOP_K_RECS) if row[f"rec_{i+1}"]]
        if not recs or target not in product_orders:
            continue
        orders_with_target = product_orders[target]
        precs = []
        for oset in orders_with_target:
            hits = sum(1 for r in recs[:k] if r in oset)
            precs.append(hits / float(k))
        if precs:
            results.append({'target': target, f'precision@{k}': float(sum(precs)/len(precs)), 'num_orders': len(precs)})
    if not results:
        safe_print("Evaluation produced no rows.")
        return None
    eval_df = pd.DataFrame(results).sort_values(f'precision@{k}', ascending=False)
    safe_print("Precision@K evaluation complete. Rows:", len(eval_df))
    return eval_df


# ------------------------------- MAIN -----------------------------------
def main():
    t0 = time.time()
    safe_print("=== Hybrid recommender (chunked) starting ===")
    # load rules
    rules = load_rules(ASSOCIATION_RULES_PATH)
    # try forecasts
    demand_df = None
    if USE_FORECASTS:
        try:
            fx = load_forecasts(FORECASTS_PATH)
            if fx is not None and not fx.empty:
                # use last forecast date (aggregate)
                last_date = fx['date'].max()
                last_fx = fx[fx['date'] == last_date]
                agg_fx = last_fx.groupby('product_name', observed=True)['forecast'].sum().reset_index().rename(columns={'forecast':'demand_score'})
                # attach recent_total for popularity (from daily_agg)
                if os.path.exists(DAILY_AGG_PATH):
                    da = pd.read_csv(DAILY_AGG_PATH, parse_dates=['date'], usecols=['date','product_name','daily_quantity'], low_memory=False)
                    recent_start = da['date'].max() - pd.Timedelta(days=MOMENTUM_RECENT_DAYS-1)
                    recent_total = da[da['date'] >= recent_start].groupby('product_name', observed=True)['daily_quantity'].sum().reset_index().rename(columns={'daily_quantity':'recent_total'})
                    agg = agg_fx.merge(recent_total, on='product_name', how='left').fillna({'recent_total':0.0})
                else:
                    agg = agg_fx.copy()
                    agg['recent_total'] = 0.0
                coverage = len(agg) / float(max(1, (pd.read_csv(DAILY_AGG_PATH, usecols=['product_name'], low_memory=False)['product_name'].nunique())))
                safe_print(f"Forecast coverage: {coverage:.3f}")
                if coverage >= MIN_FORECAST_COVERAGE:
                    demand_df = agg[['product_name','demand_score','recent_total']]
                else:
                    safe_print("Forecast coverage too low -> falling back to momentum")
        except Exception as e:
            safe_print("Forecast load error (falling back to momentum):", e)

    if demand_df is None:
        demand_df, _ = compute_momentum_daily(DAILY_AGG_PATH, recent_days=MOMENTUM_RECENT_DAYS, past_days=MOMENTUM_PAST_DAYS)

    # build recommendations
    recs = build_recommendations_from_rules(rules, demand_df, top_k_targets=TOP_K_TARGETS, top_k_recs=TOP_K_RECS, beta=BETA, gamma=GAMMA)

    # save recommendations
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUT_DIR, f"recommendations_{stamp}.csv")
    recs.to_csv(out_path, index=False)
    safe_print("Saved recommendations to:", out_path)

    # optional evaluation
    if PRECISION_AT_K_EVAL:
        safe_print("Starting chunked precision@K evaluation (this will read ORDER_PRODUCTS_PRIOR in chunks)...")
        eval_df = chunked_precision_at_k(recs, order_products_prior_path=ORDER_PRODUCTS_PRIOR, products_csv=PRODUCTS_CSV, k=K_FOR_PRECISION, chunk_size=CHUNK_SIZE)
        if eval_df is not None:
            eval_path = os.path.join(OUTPUT_DIR, f"precision_at_{K_FOR_PRECISION}_{stamp}.csv")
            eval_df.to_csv(eval_path, index=False)
            safe_print("Saved evaluation to:", eval_path)
    elapsed = time.time() - t0
    safe_print("Done. Elapsed time (s):", round(elapsed,1))


if __name__ == "__main__":
    main()


# Path to daily aggregated file produced earlier (daily_agg.csv)
DAILY_AGG_PATH = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\datasets\daily_agg.csv"

# Optional: product-level forecasts CSV created by your TS models.
# Expected columns: date (YYYY-MM-DD), product_name, forecast (numeric)
FORECASTS_PATH = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\AFEEF FYP PART1\outputs\ts\product_level_forecasts.csv"  # set to None or "" if not using

# Path to products mapping: product_id -> product_name (used for evaluation mapping)
PRODUCTS_CSV = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\datasets\products.csv"

# Very large file used only for chunked evaluation (do not load fully).
ORDER_PRODUCTS_PRIOR = r"C:\Users\Merline\Desktop\AFEEF FYP PT1\datasets\order_products__prior.csv"

# Output directory for hybrid results
OUTPUT_DIR = r"outputs/hybrid"

# Hybrid algorithm params (tweak as needed)
TOP_K_TARGETS = 50       # number of top targets (by forecast or momentum) to generate recs for
TOP_K_RECS = 6           # number of recommendations per target
BETA = 1.2               # weight for rule strength
GAMMA = 0.3              # weight for popularity / recent_total
USE_FORECASTS = True     # prefer forecasts if available and coverage >= MIN_FORECAST_COVERAGE
MIN_FORECAST_COVERAGE = 0.15  # minimal fraction of products covered by forecasts to use them
MOMENTUM_RECENT_DAYS = 7
MOMENTUM_PAST_DAYS = 28

# Evaluation / memory settings
PRECISION_AT_K_EVAL = True
K_FOR_PRECISION = 5
CHUNK_SIZE = 150_000     # number of rows per chunk when reading order_products__prior
# ---------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------- Utility helpers -------------------------
def safe_print(*args, **kwargs):
    print(*args, **kwargs)
    import sys
    sys.stdout.flush()


def parse_set_like(s) -> Set[str]:
    """
    Parse a variety of set/list string formats into a Python set of strings.
    Handles:
      - "frozenset({'Banana'})"
      - "['Banana']"
      - "{'Banana','Apple'}"
      - "Banana"
    """
    if pd.isna(s):
        return set()
    if isinstance(s, (set, list, tuple, frozenset)):
        return set(map(str, s))
    if not isinstance(s, str):
        return {str(s)}
    s = s.strip()
    # try ast.literal_eval for Python literals
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple, set, frozenset)):
            return set(map(str, val))
        return {str(val)}
    except Exception:
        pass
    # remove leading frozenset( ) etc
    s2 = s
    for prefix in ("frozenset(", "set(", "list("):
        if s2.lower().startswith(prefix):
            s2 = s2[len(prefix):]
            if s2.endswith(")"):
                s2 = s2[:-1]
    # strip braces/brackets
    s2 = s2.strip()
    if s2.startswith("{") and s2.endswith("}"):
        s2 = s2[1:-1]
    if s2.startswith("[") and s2.endswith("]"):
        s2 = s2[1:-1]
    # split by comma that are not inside quotes
    parts = []
    cur = []
    inq = False
    qchar = None
    for ch in s2:
        if ch in ("'", '"'):
            if not inq:
                inq = True
                qchar = ch
                continue
            elif qchar == ch:
                inq = False
                qchar = None
                continue
        if ch == "," and not inq:
            part = ''.join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    tail = ''.join(cur).strip()
    if tail:
        parts.append(tail)
    cleaned = []
    for p in parts:
        p = p.strip()
        if (p.startswith("'") and p.endswith("'")) or (p.startswith('"') and p.endswith('"')):
            p = p[1:-1]
        if p:
            cleaned.append(p)
    if not cleaned and s2:
        return {s2}
    return set(map(str, cleaned))


# ------------------- Load cleaned association rules --------------
def load_rules(path=ASSOCIATION_RULES_PATH):
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Association rules file not found at: {path}")
    safe_print("Loading association rules:", path)
    # read only relevant columns to save memory
    usecols = None
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception:
        df = pd.read_csv(path, dtype=str, low_memory=False)
    # attempt to find cleaned columns
    if 'antecedents_clean' in df.columns and 'consequents_clean' in df.columns:
        # already cleaned -> use these
        df['antecedents_list'] = df['antecedents_clean'].apply(lambda x: parse_set_like(x) if not pd.isna(x) else set())
        df['consequents_list'] = df['consequents_clean'].apply(lambda x: parse_set_like(x) if not pd.isna(x) else set())
    else:
        # fallback: parse 'antecedents'/'consequents'
        if 'antecedents' in df.columns and 'consequents' in df.columns:
            df['antecedents_list'] = df['antecedents'].apply(parse_set_like)
            df['consequents_list'] = df['consequents'].apply(parse_set_like)
        else:
            raise ValueError("Rules file missing expected antecedents/consequents columns")
    # normalize numeric columns if present
    for c in ['support','confidence','lift']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0).astype('float32')
        else:
            df[c] = 0.0
    safe_print("Rules loaded. Rows:", len(df))
    return df


# ------------------- Load forecasts (optional) -------------------
def load_forecasts(path=FORECASTS_PATH):
    if not path:
        return None
    if not os.path.exists(path):
        safe_print("Forecasts file not found:", path)
        return None
    safe_print("Loading forecasts (product-level):", path)
    df = pd.read_csv(path, parse_dates=['date'], low_memory=False)
    # standardize column names
    if 'product_name' not in df.columns or 'forecast' not in df.columns:
        raise ValueError("Forecasts CSV must contain 'product_name' and 'forecast' columns")
    df['product_name'] = df['product_name'].astype(str)
    df['forecast'] = pd.to_numeric(df['forecast'], errors='coerce').fillna(0.0).astype('float32')
    return df


# ------------------- Momentum fallback from daily_agg -------------
def compute_momentum_daily(daily_agg_path=DAILY_AGG_PATH,
                           recent_days=MOMENTUM_RECENT_DAYS,
                           past_days=MOMENTUM_PAST_DAYS):
    if not os.path.exists(daily_agg_path):
        raise FileNotFoundError("daily_agg not found: " + daily_agg_path)
    safe_print("Loading daily_agg (for momentum)...", daily_agg_path)
    df = pd.read_csv(daily_agg_path, usecols=['date','product_name','daily_quantity'], parse_dates=['date'], low_memory=False)
    df['product_name'] = df['product_name'].astype(str)
    df['daily_quantity'] = pd.to_numeric(df['daily_quantity'], errors='coerce').fillna(0.0).astype('float32')
    last_date = df['date'].max()
    recent_start = last_date - pd.Timedelta(days=recent_days-1)
    past_start = recent_start - pd.Timedelta(days=past_days)
    recent = df[df['date'] >= recent_start].groupby('product_name', observed=True)['daily_quantity'].mean().rename('recent_avg')
    past = df[(df['date'] >= past_start) & (df['date'] < recent_start)].groupby('product_name', observed=True)['daily_quantity'].mean().rename('past_avg')
    recent_total = df[df['date'] >= recent_start].groupby('product_name', observed=True)['daily_quantity'].sum().rename('recent_total')
    merged = pd.concat([recent, past, recent_total], axis=1).fillna(0.0)
    merged['momentum'] = (merged['recent_avg'] + 1e-9) / (merged['past_avg'] + 1e-9)
    merged = merged.reset_index().rename(columns={'index':'product_name'} if 'index' in merged.columns else {})
    merged = merged.rename(columns={'recent_total':'recent_total', 'momentum':'demand_score'})
    merged = merged[['product_name','demand_score','recent_total']]
    safe_print("Computed momentum for", len(merged), "products.")
    return merged, last_date


# ----------------- Build recommendation list --------------------
def normalize_series_col(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or (mx - mn) < 1e-12:
        return pd.Series([0.0]*len(s), index=s.index)
    return (s - mn) / (mx - mn)


def build_recommendations_from_rules(rules_df: pd.DataFrame,
                                    demand_df: pd.DataFrame,
                                    top_k_targets: int = TOP_K_TARGETS,
                                    top_k_recs: int = TOP_K_RECS,
                                    beta: float = BETA,
                                    gamma: float = GAMMA) -> pd.DataFrame:
    """
    rules_df must contain 'antecedents_list' (set), 'consequents_list' (set), 'confidence', 'lift'
    demand_df must contain 'product_name', 'demand_score', and optional 'recent_total'
    """
    safe_print("Preparing recommendations (targets: top", top_k_targets, ") ...")
    # Build mapping antecedent -> list of consequents with aggregated rule_score
    mapping = {}
    for _, r in rules_df.iterrows():
        ants = r['antecedents_list'] or set()
        cons = r['consequents_list'] or set()
        score = float(r.get('confidence', 0.0)) * float(r.get('lift', 0.0))
        conf = float(r.get('confidence', 0.0))
        lift = float(r.get('lift', 0.0))
        for a in ants:
            for c in cons:
                mapping.setdefault(str(a), []).append({'consequent': str(c), 'score': score, 'confidence': conf, 'lift': lift})

    # prepare demand df sorted by demand_score descending
    demand_df = demand_df.copy()
    demand_df['demand_score'] = pd.to_numeric(demand_df['demand_score'], errors='coerce').fillna(0.0)
    if 'recent_total' in demand_df.columns:
        demand_df['recent_total'] = pd.to_numeric(demand_df['recent_total'], errors='coerce').fillna(0.0)
    else:
        demand_df['recent_total'] = 0.0
    demand_df = demand_df.sort_values('demand_score', ascending=False).reset_index(drop=True)
    top_targets_df = demand_df.head(top_k_targets)
    # normalize demand/popularity
    top_targets_df['demand_norm'] = normalize_series_col(top_targets_df['demand_score'])
    top_targets_df['pop_norm'] = normalize_series_col(top_targets_df['recent_total'])

    rows = []
    for _, t in top_targets_df.iterrows():
        product = str(t['product_name'])
        demand_norm = float(t['demand_norm'])
        pop_norm = float(t['pop_norm'])
        candidate_list = mapping.get(product, [])
        if not candidate_list:
            # no rules; output empty recs
            row = {'target': product, 'demand_score': float(t['demand_score']), 'demand_norm': demand_norm, 'pop_norm': pop_norm}
            for i in range(top_k_recs):
                row[f"rec_{i+1}"] = ""
                row[f"rec_score_{i+1}"] = 0.0
                row[f"rec_confidence_{i+1}"] = 0.0
                row[f"rec_lift_{i+1}"] = 0.0
            rows.append(row)
            continue
        # aggregate by consequent
        agg = {}
        for c in candidate_list:
            key = c['consequent']
            if key not in agg:
                agg[key] = {'rule_score': 0.0, 'confidence_sum': 0.0, 'lift_sum': 0.0, 'count': 0}
            agg[key]['rule_score'] += c['score']
            agg[key]['confidence_sum'] += c['confidence']
            agg[key]['lift_sum'] += c['lift']
            agg[key]['count'] += 1
        recs = []
        for k,v in agg.items():
            recs.append({
                'consequent': k,
                'rule_score': v['rule_score'],
                'confidence': v['confidence_sum'] / v['count'],
                'lift': v['lift_sum'] / v['count']
            })
        recs_df = pd.DataFrame(recs)
        recs_df['rule_norm'] = normalize_series_col(recs_df['rule_score'])
        recs_df['rec_score'] = demand_norm * (1.0 + beta * recs_df['rule_norm']) * (1.0 + gamma * pop_norm)
        recs_df = recs_df.sort_values('rec_score', ascending=False).head(top_k_recs)
        out = {'target': product, 'demand_score': float(t['demand_score']), 'demand_norm': demand_norm, 'pop_norm': pop_norm}
        for i in range(top_k_recs):
            if i < len(recs_df):
                rr = recs_df.iloc[i]
                out[f"rec_{i+1}"] = rr['consequent']
                out[f"rec_score_{i+1}"] = float(rr['rec_score'])
                out[f"rec_confidence_{i+1}"] = float(rr['confidence'])
                out[f"rec_lift_{i+1}"] = float(rr['lift'])
            else:
                out[f"rec_{i+1}"] = ""
                out[f"rec_score_{i+1}"] = 0.0
                out[f"rec_confidence_{i+1}"] = 0.0
                out[f"rec_lift_{i+1}"] = 0.0
        rows.append(out)
    recs_df_out = pd.DataFrame(rows)
    safe_print("Built recommendations for", len(recs_df_out), "targets.")
    return recs_df_out


# ----------- Chunked Precision@K evaluation (memory efficient) -----------
def chunked_precision_at_k(recs_df: pd.DataFrame,
                           order_products_prior_path=ORDER_PRODUCTS_PRIOR,
                           products_csv=PRODUCTS_CSV,
                           k=K_FOR_PRECISION,
                           chunk_size=CHUNK_SIZE) -> pd.DataFrame:
    """
    Compute Precision@K using chunked reading of order_products__prior.csv.
    Approach:
      - Build set of 'relevant product names' = all targets + all recommended consequents.
      - Load products.csv mapping (product_id -> product_name).
      - Read order_products__prior.csv in chunks; keep only orders that mention any relevant product.
      - Build order -> set(product_name) for those orders only (should be much smaller).
      - For each target, compute avg precision@K across orders that contain the target.
    """
    if not os.path.exists(order_products_prior_path):
        safe_print("Order products prior file not found; skipping evaluation:", order_products_prior_path)
        return None
    if not os.path.exists(products_csv):
        safe_print("Products mapping not found; skipping evaluation:", products_csv)
        return None

    safe_print("Loading product id->name mapping from:", products_csv)
    prod_df = pd.read_csv(products_csv, dtype=str, low_memory=False)
    # flexible column names
    pid_col = 'product_id' if 'product_id' in prod_df.columns else prod_df.columns[0]
    pname_col = 'product_name' if 'product_name' in prod_df.columns else ( 'product' if 'product' in prod_df.columns else prod_df.columns[1] )
    id2name = dict(zip(prod_df[pid_col].astype(str), prod_df[pname_col].astype(str)))

    # Relevant product names (targets + recommended consequent names)
    relevant = set(recs_df['target'].astype(str).tolist())
    for i in range(TOP_K_RECS):
        relevant.update(recs_df[f"rec_{i+1}"].astype(str).unique().tolist())
    # remove empty strings
    relevant = set([r for r in relevant if r and str(r).strip()!=''])

    safe_print("Total relevant products for evaluation:", len(relevant))

    # order_id -> set(product_name) for orders that contain any relevant product
    order_items = {}
    usecols = ['order_id','product_id']
    safe_print("Reading order_products__prior in chunks (chunk_size=%d) ..." % chunk_size)
    for chunk in pd.read_csv(order_products_prior_path, usecols=usecols, chunksize=chunk_size, dtype=str):
        # map to product_name
        chunk['product_name'] = chunk['product_id'].map(id2name)
        # drop those with no mapping
        chunk = chunk.dropna(subset=['product_name'])
        # filter rows with relevant product_name
        chunk = chunk[chunk['product_name'].isin(relevant)]
        if chunk.empty:
            continue
        # aggregate per order
        for order_id, grp in chunk.groupby('order_id'):
            names = set(grp['product_name'].astype(str).tolist())
            if order_id in order_items:
                order_items[order_id].update(names)
            else:
                order_items[order_id] = names
    if not order_items:
        safe_print("No orders matched relevant products; evaluation skipped.")
        return None

    # invert to product -> list of order sets containing it
    product_orders = {}
    for order_id, pset in order_items.items():
        for p in pset:
            product_orders.setdefault(p, []).append(pset)

    results = []
    for _, row in recs_df.iterrows():
        target = row['target']
        recs = [row[f"rec_{i+1}"] for i in range(TOP_K_RECS) if row[f"rec_{i+1}"]]
        if not recs or target not in product_orders:
            continue
        orders_with_target = product_orders[target]
        precs = []
        for oset in orders_with_target:
            hits = sum(1 for r in recs[:k] if r in oset)
            precs.append(hits / float(k))
        if precs:
            results.append({'target': target, f'precision@{k}': float(sum(precs)/len(precs)), 'num_orders': len(precs)})
    if not results:
        safe_print("Evaluation produced no rows.")
        return None
    eval_df = pd.DataFrame(results).sort_values(f'precision@{k}', ascending=False)
    safe_print("Precision@K evaluation complete. Rows:", len(eval_df))
    return eval_df


# ------------------------------- MAIN -----------------------------------
def main():
    t0 = time.time()
    safe_print("=== Hybrid recommender (chunked) starting ===")
    # load rules
    rules = load_rules(ASSOCIATION_RULES_PATH)
    # try forecasts
    demand_df = None
    if USE_FORECASTS:
        try:
            fx = load_forecasts(FORECASTS_PATH)
            if fx is not None and not fx.empty:
                # use last forecast date (aggregate)
                last_date = fx['date'].max()
                last_fx = fx[fx['date'] == last_date]
                agg_fx = last_fx.groupby('product_name', observed=True)['forecast'].sum().reset_index().rename(columns={'forecast':'demand_score'})
                # attach recent_total for popularity (from daily_agg)
                if os.path.exists(DAILY_AGG_PATH):
                    da = pd.read_csv(DAILY_AGG_PATH, parse_dates=['date'], usecols=['date','product_name','daily_quantity'], low_memory=False)
                    recent_start = da['date'].max() - pd.Timedelta(days=MOMENTUM_RECENT_DAYS-1)
                    recent_total = da[da['date'] >= recent_start].groupby('product_name', observed=True)['daily_quantity'].sum().reset_index().rename(columns={'daily_quantity':'recent_total'})
                    agg = agg_fx.merge(recent_total, on='product_name', how='left').fillna({'recent_total':0.0})
                else:
                    agg = agg_fx.copy()
                    agg['recent_total'] = 0.0
                coverage = len(agg) / float(max(1, (pd.read_csv(DAILY_AGG_PATH, usecols=['product_name'], low_memory=False)['product_name'].nunique())))
                safe_print(f"Forecast coverage: {coverage:.3f}")
                if coverage >= MIN_FORECAST_COVERAGE:
                    demand_df = agg[['product_name','demand_score','recent_total']]
                else:
                    safe_print("Forecast coverage too low -> falling back to momentum")
        except Exception as e:
            safe_print("Forecast load error (falling back to momentum):", e)

    if demand_df is None:
        demand_df, _ = compute_momentum_daily(DAILY_AGG_PATH, recent_days=MOMENTUM_RECENT_DAYS, past_days=MOMENTUM_PAST_DAYS)

    # build recommendations
    recs = build_recommendations_from_rules(rules, demand_df, top_k_targets=TOP_K_TARGETS, top_k_recs=TOP_K_RECS, beta=BETA, gamma=GAMMA)

    # save recommendations
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUT_DIR, f"recommendations_{stamp}.csv")
    recs.to_csv(out_path, index=False)
    safe_print("Saved recommendations to:", out_path)

    # optional evaluation
    if PRECISION_AT_K_EVAL:
        safe_print("Starting chunked precision@K evaluation (this will read ORDER_PRODUCTS_PRIOR in chunks)...")
        eval_df = chunked_precision_at_k(recs, order_products_prior_path=ORDER_PRODUCTS_PRIOR, products_csv=PRODUCTS_CSV, k=K_FOR_PRECISION, chunk_size=CHUNK_SIZE)
        if eval_df is not None:
            eval_path = os.path.join(OUTPUT_DIR, f"precision_at_{K_FOR_PRECISION}_{stamp}.csv")
            eval_df.to_csv(eval_path, index=False)
            safe_print("Saved evaluation to:", eval_path)
    elapsed = time.time() - t0
    safe_print("Done. Elapsed time (s):", round(elapsed,1))


if __name__ == "__main__":
    main()
