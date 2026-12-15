#!/usr/bin/env python3
"""
generate_data.py : génère les 8 fichiers CSV du projet E-commerce Analytics.

Fichiers produits (dans data/raw/) :
    customers, products, marketing, orders, order_items,
    payments, shipping, returns   (+ _injected_defects.json)

Principes :
  * Les données "propres" sont d'abord générées avec des relations cohérentes
    (dates, clés, montants), puis des DÉFAUTS RÉALISTES sont injectés
    (NULL, doublons, valeurs invalides, formats de dates mixtes, orphelins...)
    pour donner un vrai travail à l'étape de nettoyage.
  * Reproductible : graine fixe (SEED = 42).
  * Réalisme : saisonnalité (pic nov-déc), tendance de croissance, boost des
    ventes pendant les campagnes marketing, produits/clients très inégaux
    (loi lognormale ~ Pareto), marges de 20 à 60 %, retours ~8 % des commandes,
    note client corrélée au retard de livraison.

Usage :
    python src/extract/generate_data.py                       # volume conseillé
    python src/extract/generate_data.py --no-defects          # données parfaites
    python src/extract/generate_data.py --customers 100000 --orders 1000000 \
           --products 10000 --campaigns 500                   # version avancée
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

SEED = 42
START = pd.Timestamp("2022-01-01")  # début des commandes
END = pd.Timestamp("2024-12-31")  # fin des commandes
REG_START = pd.Timestamp("2021-01-01")  # début des inscriptions clients
REG_END = pd.Timestamp("2024-11-30")

# country: (region, cities, weight)  -> la region servira à dim_location
LOCATIONS = {
    "France": ("Europe", ["Paris", "Lyon", "Marseille", "Toulouse", "Bordeaux", "Lille"], 0.22),
    "Germany": ("Europe", ["Berlin", "Munich", "Hamburg", "Cologne"], 0.12),
    "United Kingdom": ("Europe", ["London", "Manchester", "Birmingham"], 0.12),
    "Spain": ("Europe", ["Madrid", "Barcelona", "Valencia"], 0.08),
    "Italy": ("Europe", ["Rome", "Milan", "Naples"], 0.07),
    "United States": ("North America", ["New York", "Los Angeles", "Chicago", "Houston"], 0.18),
    "Canada": ("North America", ["Toronto", "Montreal", "Vancouver"], 0.06),
    "Brazil": ("South America", ["Sao Paulo", "Rio de Janeiro"], 0.05),
    "Morocco": ("Africa", ["Casablanca", "Rabat", "Marrakech"], 0.04),
    "Madagascar": ("Africa", ["Antananarivo", "Antsirabe", "Toamasina"], 0.03),
    "Japan": ("Asia", ["Tokyo", "Osaka"], 0.03),
}

# category -> subcategory -> (prix min, prix max)
CATEGORIES = {
    "Electronics": {"Smartphones": (150, 900), "Laptops": (400, 1800),
                    "Headphones": (20, 350), "Accessories": (5, 80)},
    "Home & Kitchen": {"Cookware": (15, 150), "Furniture": (50, 600),
                       "Appliances": (30, 400), "Decor": (8, 120)},
    "Fashion": {"Men": (15, 150), "Women": (15, 200),
                "Shoes": (30, 180), "Accessories": (8, 90)},
    "Beauty": {"Skincare": (8, 90), "Makeup": (6, 70), "Fragrance": (20, 150)},
    "Sports": {"Fitness": (10, 300), "Outdoor": (15, 350), "Team Sports": (8, 120)},
    "Books & Toys": {"Books": (5, 35), "Toys": (8, 90), "Games": (10, 70)},
}
BRANDS = ["Nova", "Apex", "Zenith", "Orion", "Lumen", "Vertex", "Aurora", "Helix",
          "Quanta", "Terra", "Solis", "Nimbus", "Pulse", "Atlas", "Verde", "Echo",
          "Fusion", "Kairo", "Mistral", "Onyx", "Polar", "Raven", "Sable", "Tidal", "Vivid"]
RETURN_PROB = {"Fashion": 0.06, "Electronics": 0.04, "Home & Kitchen": 0.03,
               "Beauty": 0.025, "Sports": 0.03, "Books & Toys": 0.02}
RETURN_REASONS = ["Defective", "Wrong Item", "Not as Described", "Changed Mind",
                  "Wrong Size", "Arrived Late"]
CHANNELS = ["Email", "Social Media", "Search Ads", "Display", "Affiliate", "Influencer"]
THEMES = ["Spring Sale", "Summer Deals", "Back to School", "Black Friday",
          "Christmas", "New Year", "Flash Sale", "Loyalty"]

# méthode d'expédition: (transit min, transit max, délai promis SLA, coût de base)
SHIPPING = {"Standard": (3, 6, 6, 4.99), "Express": (1, 3, 3, 12.99), "Economy": (5, 9, 10, 2.99)}
MONTH_FACTOR = np.array([0.90, 0.85, 0.95, 0.95, 1.00, 1.00, 0.95, 0.90, 1.00, 1.05, 1.50, 1.60])


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def days(n, rng, lo, hi):
    """n durées aléatoires (entiers lo..hi inclus) sous forme de Timedelta."""
    return pd.to_timedelta(rng.integers(lo, hi + 1, n), unit="D")


# ----------------------------------------------------------------------------
# 1. Générateurs de données PROPRES
# ----------------------------------------------------------------------------
def gen_customers(n, rng, fake):
    gender = rng.choice(["Male", "Female"], size=n, p=[0.48, 0.52])
    first = [fake.first_name_male() if g == "Male" else fake.first_name_female() for g in gender]
    last = [fake.last_name() for _ in range(n)]
    countries = list(LOCATIONS)
    p = np.array([LOCATIONS[c][2] for c in countries])
    country = rng.choice(countries, size=n, p=p / p.sum())
    city = [LOCATIONS[c][1][rng.integers(len(LOCATIONS[c][1]))] for c in country]
    domains = rng.choice(["gmail.com", "yahoo.com", "outlook.com", "proton.me"], size=n)
    ids = np.arange(1, n + 1)
    email = [f"{slug(f)}.{slug(l)}{i}@{d}" for f, l, i, d in zip(first, last, ids, domains)]
    # âge 21-75 ans => toujours majeur à l'inscription
    birth = END - pd.to_timedelta(rng.integers(21 * 365, 75 * 365, n), unit="D")
    reg_span = (REG_END - REG_START).days
    reg = REG_START + pd.to_timedelta(rng.integers(0, reg_span + 1, n), unit="D")
    return pd.DataFrame({
        "customer_id": ids, "first_name": first, "last_name": last, "gender": gender,
        "birth_date": birth, "email": email, "city": city, "country": country,
        "registration_date": reg,
        "customer_segment": rng.choice(["Consumer", "Corporate", "Home Office"],
                                       size=n, p=[0.60, 0.25, 0.15]),
    })


def gen_products(n, rng):
    combos = [(c, s, lo, hi) for c, subs in CATEGORIES.items() for s, (lo, hi) in subs.items()]
    pick = rng.integers(0, len(combos), n)
    lo = np.array([combos[i][2] for i in pick], dtype=float)
    hi = np.array([combos[i][3] for i in pick], dtype=float)
    price = np.round(np.floor(lo + (hi - lo) * rng.beta(1.5, 3.0, n)) + 0.99, 2)
    margin = rng.uniform(0.20, 0.60, n)  # marge de 20 à 60 % du prix de vente
    cost = np.round(price * (1 - margin), 2)
    ids = np.arange(1, n + 1)
    brand = rng.choice(BRANDS, size=n)
    adj = rng.choice(["Pro", "Lite", "Max", "Plus", "Classic", "Mini", "Ultra"], size=n)
    df = pd.DataFrame({
        "product_id": ids,
        "product_name": [f"{b} {combos[i][1]} {a} {pid}" for b, i, a, pid in zip(brand, pick, adj, ids)],
        "category": [combos[i][0] for i in pick],
        "subcategory": [combos[i][1] for i in pick],
        "brand": brand, "unit_cost": cost, "unit_price": price,
        "stock_quantity": rng.integers(0, 501, n),
    })
    popularity = rng.lognormal(0, 1.3, n)  # quelques best-sellers, longue traîne
    return df, popularity / popularity.sum()


def gen_marketing(n, rng):
    channel = rng.choice(CHANNELS, size=n)
    start = pd.Series(START + pd.to_timedelta(rng.integers(0, (END - START).days - 14, n), unit="D"))
    end = (start + pd.to_timedelta(rng.integers(14, 61, n), unit="D")).clip(upper=END)
    budget = np.round(rng.uniform(2000, 40000, n), 0)
    impressions = (budget * rng.uniform(40, 120, n)).astype(int)
    clicks = (impressions * rng.uniform(0.008, 0.04, n)).astype(int)
    conversions = (clicks * rng.uniform(0.01, 0.06, n)).astype(int)
    ids = np.arange(1, n + 1)
    theme = rng.choice(THEMES, size=n)
    return pd.DataFrame({
        "campaign_id": ids,
        "campaign_name": [f"{t} - {c} #{i}" for t, c, i in zip(theme, channel, ids)],
        "channel": channel, "start_date": start, "end_date": end, "budget": budget,
        "impressions": impressions, "clicks": clicks, "conversions": conversions,
    })


def build_clean_tables(args, rng, fake):
    customers = gen_customers(args.customers, rng, fake)
    products, popularity = gen_products(args.products, rng)
    marketing = gen_marketing(args.campaigns, rng)

    # ---- Poids journaliers : saisonnalité x week-end x tendance x marketing
    all_days = pd.date_range(START, END, freq="D")
    t = np.arange(len(all_days)) / len(all_days)
    w = (MONTH_FACTOR[all_days.month.to_numpy() - 1]
         * np.where(all_days.weekday.to_numpy() >= 5, 1.10, 1.0)
         * (1 + 0.6 * t))
    daily_spend = np.zeros(len(all_days))
    for c in marketing.itertuples():
        mask = np.asarray((all_days >= c.start_date) & (all_days <= c.end_date))
        if mask.any():
            daily_spend[mask] += c.budget / mask.sum()
    if daily_spend.max() > 0:
        w = w * (1 + 0.8 * daily_spend / daily_spend.max())  # => corrélation pub vs CA
    order_dates = np.sort(all_days.to_numpy()[rng.choice(len(all_days), size=args.orders, p=w / w.sum())])

    # ---- Affectation client : uniquement des clients DÉJÀ inscrits, activité inégale
    cs = customers.sort_values("registration_date").reset_index(drop=True)
    reg = cs["registration_date"].to_numpy()
    cum = np.cumsum(rng.lognormal(0, 1.0, len(cs)))
    n_elig = np.maximum(np.searchsorted(reg, order_dates, side="right"), 1)
    r = rng.random(args.orders) * cum[n_elig - 1]
    idx = np.minimum(np.searchsorted(cum, r, side="right"), n_elig - 1)
    order_dates = np.maximum(order_dates, reg[idx])

    orders = pd.DataFrame({"customer_id": cs["customer_id"].to_numpy()[idx], "order_date": order_dates})
    orders = orders.sort_values("order_date", kind="stable").reset_index(drop=True)
    orders.insert(0, "order_id", np.arange(1, len(orders) + 1))
    n = len(orders)
    orders["order_status"] = np.where(rng.random(n) < 0.05, "Cancelled", "Completed")
    cancelled = (orders["order_status"] == "Cancelled").to_numpy()

    # ---- Lignes de commande
    n_items = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.35, 0.35, 0.15, 0.10, 0.05])
    items = pd.DataFrame({"order_id": np.repeat(orders["order_id"].to_numpy(), n_items)})
    items["product_id"] = rng.choice(products["product_id"].to_numpy(), size=len(items), p=popularity)
    items = items.drop_duplicates(["order_id", "product_id"]).reset_index(drop=True)
    m = len(items)
    items.insert(0, "order_item_id", np.arange(1, m + 1))
    items["quantity"] = rng.choice([1, 2, 3, 4, 5], size=m, p=[0.60, 0.22, 0.10, 0.05, 0.03])
    items["unit_price"] = items["product_id"].map(products.set_index("product_id")["unit_price"])
    items["discount"] = rng.choice([0, 0.05, 0.10, 0.15, 0.20, 0.30], size=m,
                                   p=[0.60, 0.12, 0.12, 0.08, 0.06, 0.02])
    items["line_total"] = (items["quantity"] * items["unit_price"] * (1 - items["discount"])).round(2)
    order_total = items.groupby("order_id")["line_total"].sum()

    # ---- Expédition (pas pour les commandes annulées)
    so = orders[~cancelled].reset_index(drop=True)
    k = len(so)
    method = pd.Series(rng.choice(list(SHIPPING), size=k, p=[0.60, 0.25, 0.15]))
    lo = method.map({m_: v[0] for m_, v in SHIPPING.items()}).to_numpy()
    hi = method.map({m_: v[1] for m_, v in SHIPPING.items()}).to_numpy()
    sla = method.map({m_: v[2] for m_, v in SHIPPING.items()}).to_numpy()
    base = method.map({m_: v[3] for m_, v in SHIPPING.items()}).to_numpy()
    transit = lo + (rng.random(k) * (hi - lo + 1)).astype(int)
    transit = transit + np.where(rng.random(k) < 0.12, rng.integers(2, 7, k), 0)  # incidents
    delay_over = np.maximum(0, transit - sla)
    ship_date = so["order_date"] + days(k, rng, 1, 3)
    deliv_date = ship_date + pd.to_timedelta(transit, unit="D")
    in_transit = (deliv_date > END).to_numpy()
    status = np.where(in_transit, "In Transit", np.where(delay_over > 0, "Delayed", "Delivered"))
    cost = np.round(np.clip(base + rng.normal(0, 0.25, k), 0.99, None), 2)
    subtotal = so["order_id"].map(order_total).to_numpy()
    cost = np.where((method == "Standard").to_numpy() & (subtotal >= 150), 0.0, cost)
    shipping = pd.DataFrame({
        "shipping_id": so["order_id"], "order_id": so["order_id"],
        "shipping_date": ship_date, "delivery_date": deliv_date.mask(in_transit),
        "shipping_method": method, "shipping_cost": cost, "delivery_status": status,
    })

    # ---- Retours (uniquement sur des lignes livrées)
    cand = items.copy()
    cand["delivery_date"] = cand["order_id"].map(shipping.set_index("order_id")["delivery_date"])
    cand = cand[cand["delivery_date"].notna()]
    cand = cand[rng.random(len(cand)) < cand["product_id"].map(
        products.set_index("product_id")["category"]).map(RETURN_PROB).to_numpy()]
    cand = cand.reset_index(drop=True)
    q = rng.integers(1, cand["quantity"].to_numpy() + 1)
    returns = pd.DataFrame({
        "order_id": cand["order_id"], "product_id": cand["product_id"],
        "return_date": (cand["delivery_date"] + days(len(cand), rng, 1, 30)).clip(upper=END),
        "return_reason": rng.choice(RETURN_REASONS, size=len(cand), p=[0.25, 0.10, 0.20, 0.25, 0.15, 0.05]),
        "quantity": q,
        "refund_amount": np.round(q * cand["unit_price"] * (1 - cand["discount"]), 2),
    }).sort_values("return_date", kind="stable").reset_index(drop=True)
    returns.insert(0, "return_id", np.arange(1, len(returns) + 1))
    returned = orders["order_id"].isin(returns["order_id"]).to_numpy()
    orders.loc[returned, "order_status"] = "Returned"

    # ---- Note client : baisse avec le retard et les retours, ~35 % sans avis
    delay_by_order = pd.Series(delay_over, index=so["order_id"])
    delivered = pd.Series(~in_transit, index=so["order_id"])
    o_delay = orders["order_id"].map(delay_by_order).to_numpy()
    score = np.rint(np.clip(4.6 - 0.4 * np.nan_to_num(o_delay) - 1.0 * returned
                            + rng.normal(0, 0.8, n), 1, 5))
    has_review = orders["order_id"].map(delivered).fillna(False).to_numpy(dtype=bool) & (rng.random(n) > 0.35)
    orders["review_score"] = pd.Series(np.where(has_review, score, np.nan)).astype("Int64")

    # ---- Paiements
    pay_status = np.full(n, "Paid", dtype=object)
    pay_status[returned] = "Partially Refunded"
    pay_status[cancelled] = np.where(rng.random(cancelled.sum()) < 0.6, "Failed", "Refunded")
    ship_cost = orders["order_id"].map(shipping.set_index("order_id")["shipping_cost"]).fillna(0)
    payments = pd.DataFrame({
        "payment_id": orders["order_id"], "order_id": orders["order_id"],
        "payment_date": orders["order_date"] + days(n, rng, 0, 1),
        "payment_method": rng.choice(["Credit Card", "PayPal", "Debit Card", "Bank Transfer", "Mobile Money"],
                                     size=n, p=[0.45, 0.25, 0.15, 0.08, 0.07]),
        "payment_status": pay_status,
        "amount": (orders["order_id"].map(order_total) + ship_cost).round(2),
    })

    orders["payment_id"] = orders["order_id"]
    orders["shipping_id"] = orders["order_id"].where(~cancelled).astype("Int64")  # NULL légitime si annulée
    orders = orders[["order_id", "customer_id", "order_date", "order_status",
                     "payment_id", "shipping_id", "review_score"]]

    tables = {
        "customers": customers, "products": products, "marketing": marketing,
        "orders": orders, "order_items": items.drop(columns="line_total"),
        "payments": payments, "shipping": shipping, "returns": returns,
    }
    kpis = {
        "Commandes": n, "Clients": len(customers), "Lignes de commande": m,
        "CA brut hors annulées (€)": round(float(order_total[~cancelled].sum()), 2),
        "Panier moyen (€)": round(float(order_total[~cancelled].mean()), 2),
        "Taux de retour (% commandes)": round(100 * returned.sum() / (~cancelled).sum(), 2),
        "Taux de retard livraison (%)": round(100 * float((status == "Delayed").mean()), 2),
        "Note moyenne": round(float(orders["review_score"].dropna().mean()), 2),
    }
    return tables, kpis


# ----------------------------------------------------------------------------
# 2. Injection de DÉFAUTS réalistes
# ----------------------------------------------------------------------------
DATE_COLS = {
    "customers": ["birth_date", "registration_date"], "orders": ["order_date"],
    "payments": ["payment_date"], "shipping": ["shipping_date", "delivery_date"],
    "returns": ["return_date"], "marketing": ["start_date", "end_date"],
}


def inject_defects(tables, rng):
    """Retourne (tables_sales, journal). Les dates sont converties en texte ISO."""
    t = {name: df.copy() for name, df in tables.items()}
    for name, cols in DATE_COLS.items():
        for c in cols:
            t[name][c] = pd.to_datetime(t[name][c]).dt.strftime("%Y-%m-%d")
    log: dict[str, dict[str, int]] = {name: {} for name in t}

    def sample(df, frac, min_n=1):
        k = min(len(df), max(min_n, int(round(len(df) * frac))))
        return rng.choice(df.index.to_numpy(), size=k, replace=False)

    def rec(table, label, idx):
        log[table][label] = int(len(idx))

    def set_null(table, col, frac):
        df = t[table]
        idx = sample(df, frac)
        df.loc[idx, col] = np.nan
        rec(table, f"{col}: valeurs NULL", idx)

    def set_val(table, col, frac, values, label, where=None):
        df = t[table]
        src = df if where is None else df[where(df)]
        idx = sample(src, frac)
        df.loc[idx, col] = values(idx) if callable(values) else values
        rec(table, label, idx)

    def add_dups(table, frac, key):
        df = t[table]
        dup = df.sample(n=max(1, int(round(len(df) * frac))), random_state=int(rng.integers(1_000_000_000)))
        t[table] = pd.concat([df, dup]).sort_values(key, kind="stable").reset_index(drop=True)
        log[table]["lignes dupliquées (exactes)"] = int(len(dup))

    # ---------------- customers
    set_null("customers", "email", 0.03)
    set_null("customers", "birth_date", 0.02)
    set_null("customers", "city", 0.02)
    gmap = {"Male": ["M", "male", "MALE", "m"], "Female": ["F", "female", "FEMALE", "f"]}
    c = t["customers"]
    idx = sample(c, 0.08)
    c.loc[idx, "gender"] = [gmap[g][rng.integers(4)] for g in c.loc[idx, "gender"]]
    rec("customers", "gender: libellés incohérents (M/male/F...)", idx)
    idx = sample(c, 0.02)
    c.loc[idx, "registration_date"] = pd.to_datetime(c.loc[idx, "registration_date"]).dt.strftime("%d/%m/%Y")
    rec("customers", "registration_date: format JJ/MM/AAAA", idx)
    idx = sample(c, 0.02)
    c.loc[idx, "email"] = c.loc[idx, "email"].str.upper() + " "
    rec("customers", "email: majuscules + espace final", idx)
    set_val("customers", "birth_date", 0.002,
            lambda i: [f"{y}-06-15" for y in rng.integers(2026, 2032, len(i))],
            "birth_date: dates futures")
    add_dups("customers", 0.01, "customer_id")

    # ---------------- products
    set_null("products", "brand", 0.02)
    set_val("products", "unit_price", 0.004, lambda i: -t["products"].loc[i, "unit_price"],
            "unit_price: prix négatifs")
    set_val("products", "unit_cost", 0.005, lambda i: (t["products"].loc[i, "unit_price"].abs() * 1.3).round(2),
            "unit_cost > unit_price (marge négative)")
    set_val("products", "stock_quantity", 0.004, lambda i: -rng.integers(1, 50, len(i)),
            "stock_quantity: valeurs négatives")
    p = t["products"]
    idx = sample(p, 0.03)
    p.loc[idx, "product_name"] = "  " + p.loc[idx, "product_name"].str.upper() + "  "
    rec("products", "product_name: casse + espaces", idx)
    add_dups("products", 0.01, "product_id")

    # ---------------- orders
    max_cust = int(tables["customers"]["customer_id"].max())
    o = t["orders"]
    idx = sample(o, 0.03)
    o.loc[idx, "order_status"] = [s.lower() if rng.random() < 0.5 else s.upper() for s in o.loc[idx, "order_status"]]
    rec("orders", "order_status: casse incohérente", idx)
    set_null("orders", "order_date", 0.002)
    set_val("orders", "order_date", 0.001, "2031-03-15", "order_date: date future")
    set_val("orders", "customer_id", 0.003, lambda i: max_cust + rng.integers(1, 500, len(i)),
            "customer_id orphelin (client inexistant)")
    set_val("orders", "review_score", 0.002, lambda i: rng.choice([0, 6, 9], size=len(i)),
            "review_score hors de [1;5]", where=lambda d: d["review_score"].notna())
    add_dups("orders", 0.005, "order_id")

    # ---------------- order_items
    max_prod = int(tables["products"]["product_id"].max())
    set_val("order_items", "quantity", 0.003, lambda i: rng.choice([0, -1, -2], size=len(i)),
            "quantity <= 0")
    set_val("order_items", "discount", 0.0015, lambda i: rng.choice([1.5, -0.1, 2.0], size=len(i)),
            "discount hors de [0;1]")
    set_val("order_items", "product_id", 0.002, lambda i: max_prod + rng.integers(1, 100, len(i)),
            "product_id orphelin")
    set_null("order_items", "unit_price", 0.005)
    add_dups("order_items", 0.003, "order_item_id")

    # ---------------- payments
    set_null("payments", "payment_method", 0.02)
    set_null("payments", "payment_date", 0.01)
    set_val("payments", "amount", 0.002, lambda i: -t["payments"].loc[i, "amount"], "amount négatif")
    add_dups("payments", 0.003, "payment_id")

    # ---------------- shipping
    s = t["shipping"]
    sub = s[s["delivery_date"].notna()]
    idx = sample(sub, 0.005)
    s.loc[idx, "delivery_date"] = (pd.to_datetime(s.loc[idx, "shipping_date"]) - pd.Timedelta(days=2)).dt.strftime("%Y-%m-%d")
    rec("shipping", "delivery_date < shipping_date", idx)
    sub = s[s["delivery_status"] == "Delivered"]
    idx = sample(sub, 0.01)
    s.loc[idx, "delivery_date"] = np.nan
    rec("shipping", "statut Delivered mais delivery_date NULL", idx)
    set_null("shipping", "delivery_status", 0.01)
    set_val("shipping", "shipping_cost", 0.002, lambda i: -t["shipping"].loc[i, "shipping_cost"].abs() - 1,
            "shipping_cost négatif")

    # ---------------- returns
    set_null("returns", "return_reason", 0.03)
    set_null("returns", "refund_amount", 0.01)
    set_val("returns", "return_date", 0.003, "2021-06-01", "return_date antérieure à toute commande")
    set_val("returns", "refund_amount", 0.002, lambda i: -t["returns"].loc[i, "refund_amount"].abs() - 1,
            "refund_amount négatif")
    set_val("returns", "quantity", 0.002, 0, "quantity = 0")
    add_dups("returns", 0.005, "return_id")

    # ---------------- marketing (petite table : ~1 défaut de chaque)
    mk = t["marketing"]
    idx = sample(mk, 0.05)
    mk.loc[idx, ["start_date", "end_date"]] = mk.loc[idx, ["end_date", "start_date"]].to_numpy()
    rec("marketing", "end_date < start_date", idx)
    set_val("marketing", "clicks", 0.05, lambda i: t["marketing"].loc[i, "impressions"] * 2,
            "clicks > impressions")
    set_val("marketing", "conversions", 0.05, lambda i: t["marketing"].loc[i, "clicks"] * 3 + 1,
            "conversions > clicks")
    set_null("marketing", "budget", 0.05)

    return t, log


# ----------------------------------------------------------------------------
# 3. Programme principal
# ----------------------------------------------------------------------------
def parse_args():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Génère les CSV du projet E-commerce Analytics.")
    ap.add_argument("--customers", type=int, default=10_000)
    ap.add_argument("--products", type=int, default=500)
    ap.add_argument("--orders", type=int, default=50_000)
    ap.add_argument("--campaigns", type=int, default=20)
    ap.add_argument("--out", type=Path, default=root / "data" / "raw")
    ap.add_argument("--no-defects", action="store_true", help="ne pas injecter de défauts")
    return ap.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(SEED)
    Faker.seed(SEED)
    fake = Faker()

    print("1/3 Génération des données propres...")
    tables, kpis = build_clean_tables(args, rng, fake)

    if args.no_defects:
        log = {}
        for name, cols in DATE_COLS.items():
            for c in cols:
                tables[name][c] = pd.to_datetime(tables[name][c]).dt.strftime("%Y-%m-%d")
    else:
        print("2/3 Injection de défauts réalistes...")
        tables, log = inject_defects(tables, rng)

    print("3/3 Écriture des CSV...")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = args.out / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"   {name + '.csv':<18}{len(df):>9,} lignes  {path.stat().st_size / 1e6:>6.2f} Mo")
    if log:
        (args.out / "_injected_defects.json").write_text(
            json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"   _injected_defects.json (corrigé de l'étape nettoyage : ne le regardez pas avant !)")

    print("\nKPI de référence (calculés sur les données PROPRES, avant défauts) :")
    for k, v in kpis.items():
        print(f"   {k:<32}{v:>14,}")


if __name__ == "__main__":
    main()