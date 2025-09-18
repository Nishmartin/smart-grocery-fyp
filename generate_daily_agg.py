import os
import pandas as pd
from datetime import datetime, timedelta

# ---- CONFIG ----
ORDERS_PATH = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/orders.csv"
ORDER_PRODUCTS_PRIOR = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/order_products__prior.csv"
ORDER_PRODUCTS_TRAIN = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/order_products__train.csv"
PRODUCTS_PATH = "C:/Users/Merline/Desktop/AFEEF FYP PT1/datasets/products.csv"

OUTPUT_DAILY_AGG = "daily_agg.csv"
REFERENCE_DATE = "2017-12-31"   # set anchor date for each user's most recent order (change if you want)
USE_CHUNKS = False              # set True if order_products files are huge and memory is limited
CHUNK_SIZE = 50000         # chunk size when USE_CHUNKS=True
# ----------------

def load_orders(path=ORDERS_PATH):
    print(f"Loading orders from {path} ...")
    df = pd.read_csv(path)
    # check for existing date column
    date_cols = [c for c in df.columns if 'date' in c.lower()]
    if len(date_cols) > 0:
        date_col = date_cols[0]
        print(f"Found existing date column '{date_col}', using it as order date.")
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.rename(columns={date_col: 'order_date'})
        return df
    # ensure necessary columns exist
    required = {'order_id', 'user_id', 'order_number', 'days_since_prior_order'}
    if not required.issubset(set(df.columns)):
        missing = required - set(df.columns)
        raise ValueError(f"Orders file missing required columns: {missing}")
    # keep needed columns
    df = df[['order_id', 'user_id', 'order_number', 'days_since_prior_order']]
    return df


def reconstruct_dates_per_user(orders_df, ref_date_str=REFERENCE_DATE):
    """
    Reconstructs an 'order_date' column per order by assuming the most recent order for each user
    occurred on ref_date, then walking backward by days_since_prior_order to earlier orders.
    Returns orders_df with a new 'order_date' (datetime64[ns]).
    """
    print("Reconstructing order dates using reference date:", ref_date_str)
    ref_date = pd.to_datetime(ref_date_str)
    # Ensure days_since_prior_order is numeric (NaN -> 0 for first order)
    orders_df['days_since_prior_order'] = pd.to_numeric(orders_df['days_since_prior_order'], errors='coerce').fillna(0).astype(int)

    # We'll build a new column
    orders_df = orders_df.sort_values(['user_id', 'order_number'], ascending=[True, True])
    orders_df['order_date'] = pd.NaT

    # Process user by user; to avoid huge memory, iterate groups
    users = orders_df['user_id'].unique()
    print(f"Processing {len(users)} users (this may take a few minutes)...")
    out_rows = []
    # We'll iterate over grouped DataFrame using groupby to be memory-friendly
    for user_id, group in orders_df.groupby('user_id', sort=False):
        # group is sorted by order_number ascending
        # we assign last_order_date = ref_date, then iterate reversed to compute previous
        group = group.sort_values('order_number')  # ascending
        n = len(group)
        # start from last order
        current_date = ref_date
        dates = [None] * n
        # iterate reversed indexes
        idxs = list(range(n-1, -1, -1))
        # convert to list for fast access
        dspo = group['days_since_prior_order'].values
        order_ids = group['order_id'].values
        # reversed iteration: assign date for current, then decrement by days_since_prior_order of current
        for i_rev_pos, idx in enumerate(idxs):
            # position in normal order = idx
            dates[idx] = current_date
            days_gap = int(dspo[idx]) if not pd.isna(dspo[idx]) else 0
            # previous order date is current_date - days_gap
            current_date = current_date - pd.Timedelta(days=days_gap)
        # now attach dates back
        group = group.copy()
        group['order_date'] = dates
        out_rows.append(group)
    # concat results
    orders_with_dates = pd.concat(out_rows, ignore_index=True)
    print("Reconstructed dates for all orders.")
    return orders_with_dates


def load_order_products(prior_path=ORDER_PRODUCTS_PRIOR, train_path=ORDER_PRODUCTS_TRAIN, use_chunks=USE_CHUNKS, chunk_size=CHUNK_SIZE):
    """
    Loads order_products prior + train into a single DataFrame containing at least order_id, product_id.
    If files are very big, use_chunks=True to process and aggregate in chunks.
    """
    print("Loading order_products files...")
    if use_chunks:
        # read in chunks and append; here we aggregate counts per order_id/product_id within each chunk
        def iter_chunks(path):
            for chunk in pd.read_csv(path, chunksize=chunk_size):
                yield chunk[['order_id', 'product_id']]
        frames = []
        for path in [prior_path, train_path]:
            if not os.path.exists(path):
                print(f"Warning: {path} not found, skipping.")
                continue
            for chunk in pd.read_csv(path, usecols=['order_id', 'product_id'], chunksize=chunk_size):
                frames.append(chunk)
        if len(frames) == 0:
            raise FileNotFoundError("No order_products files found")
        df = pd.concat(frames, ignore_index=True)
    else:
        dfs = []
        for p in [prior_path, train_path]:
            if not os.path.exists(p):
                print(f"Warning: {p} not found, skipping.")
                continue
            dfs.append(pd.read_csv(p, usecols=['order_id', 'product_id']))
        if len(dfs) == 0:
            raise FileNotFoundError("No order_products files found")
        df = pd.concat(dfs, ignore_index=True)
    print("Loaded order_products combined shape:", df.shape)
    return df


def load_products(path=PRODUCTS_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Products file not found: {path}")
    print("Loading products metadata...")
    p = pd.read_csv(path)
    # ensure columns product_id, product_name exist
    if 'product_id' not in p.columns or ('product_name' not in p.columns and 'product' not in p.columns):
        raise ValueError("Products file must contain 'product_id' and 'product_name' (or 'product').")
    if 'product_name' not in p.columns and 'product' in p.columns:
        p = p.rename(columns={'product':'product_name'})
    return p[['product_id', 'product_name']]


def build_daily_agg(orders_with_dates, order_products, products_df, outpath=OUTPUT_DAILY_AGG):
    """
    Merges orders_with_dates with order_products and products, then aggregates by date and product_id.
    Output CSV columns: date, product_id, product_name, daily_quantity
    """
    print("Merging orders with order_products...")
    # merge order_products (fact) with orders to get dates
    # order_products may be large — merge on 'order_id'
    merged = order_products.merge(orders_with_dates[['order_id', 'order_date']], on='order_id', how='left')
    # Some order_ids may be missing dates (if they were in order_products but not orders) — drop or fill
    missing_dates = merged['order_date'].isna().sum()
    if missing_dates > 0:
        print(f"Warning: {missing_dates} order_products rows have no matching order_date. Dropping those rows.")
        merged = merged.dropna(subset=['order_date'])
    # convert order_date column to date (no time)
    merged['date'] = pd.to_datetime(merged['order_date']).dt.date
    # aggregate counts per date & product_id
    print("Aggregating daily product quantities...")
    agg = merged.groupby(['date','product_id']).size().reset_index(name='daily_quantity')
    # map product_name
    agg = agg.merge(products_df, on='product_id', how='left')
    # reorder columns
    agg = agg[['date','product_id','product_name','daily_quantity']]
    # sort for readability
    agg = agg.sort_values(['date','daily_quantity'], ascending=[True, False]).reset_index(drop=True)
    # save as CSV (date as ISO string)
    agg['date'] = pd.to_datetime(agg['date'])
    agg.to_csv(outpath, index=False)
    print(f"Saved daily aggregation to {outpath} (rows: {len(agg)})")
    return agg


def main():
    # load orders
    orders = load_orders(ORDERS_PATH)
    # If orders already has 'order_date' column, use it; otherwise reconstruct
    if 'order_date' in orders.columns and orders['order_date'].notna().any():
        print("Orders file contains 'order_date'. Using existing dates.")
        orders_with_dates = orders.copy()
    else:
        orders_with_dates = reconstruct_dates_per_user(orders, ref_date_str=REFERENCE_DATE)

    # Load order_products
    order_products = load_order_products()
    # Load products metadata
    products = load_products()

    # Build daily_agg
    daily_agg = build_daily_agg(orders_with_dates, order_products, products, outpath=OUTPUT_DAILY_AGG)
    print("Done. Example top rows:")
    print(daily_agg.head(10))

if __name__ == "__main__":
    main()
