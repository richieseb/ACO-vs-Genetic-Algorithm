"""
NIC project: ACO vs Genetic Algorithm on the Travelling Salesman Problem
Interactive dashboard built with Plotly Dash.

Run:   python app.py      then open http://127.0.0.1:8050
"""
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dash_table, dcc, html
from scipy.stats import mannwhitneyu

# ---------------------------------------------------------------- problem ---


def make_cities(n, seed):
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)) * 100


def dist_matrix(c):
    d = c[:, None, :] - c[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def tour_len(dist, tour):
    return dist[tour, np.roll(tour, -1)].sum()


# -------------------------------------------------------------------- ACO ---


def run_aco(dist, n_ants, n_iter, alpha, beta, rho, Q, rng):
    """Ant System. All ants build their tours at the same time (vectorised with NumPy)."""
    n = len(dist)
    with np.errstate(divide="ignore"):
        eta = np.where(dist > 0, 1.0 / dist, 0.0)
    tau = np.ones((n, n))
    best, best_tour, history = np.inf, None, []
    rows = np.arange(n_ants)

    for _ in range(n_iter):
        weights = (tau ** alpha) * (eta ** beta)
        cur = rng.integers(n, size=n_ants)
        visited = np.zeros((n_ants, n), bool)
        visited[rows, cur] = True
        tours = np.empty((n_ants, n), dtype=np.int64)
        tours[:, 0] = cur
        for step in range(1, n):
            w = weights[cur] * ~visited
            tot = w.sum(1)
            bad = ~(tot > 0)  # zero or NaN weights: pick any unvisited city
            if bad.any():
                w[bad] = ~visited[bad]
            cs = np.cumsum(w, axis=1)
            r = rng.random(n_ants) * cs[:, -1]
            nxt = np.minimum((cs < r[:, None]).sum(1), n - 1)
            wrong = visited[rows, nxt]  # floating-point edge case
            if wrong.any():
                nxt[wrong] = (~visited[wrong]).argmax(1)
            visited[rows, nxt] = True
            tours[:, step] = nxt
            cur = nxt

        nxt_city = np.roll(tours, -1, axis=1)
        lens = dist[tours, nxt_city].sum(1)
        i = lens.argmin()
        if lens[i] < best:
            best, best_tour = lens[i], tours[i].copy()

        tau *= 1 - rho  # evaporation
        dep = np.repeat(Q / lens, n)  # deposit on every edge of every tour
        np.add.at(tau, (tours.ravel(), nxt_city.ravel()), dep)
        np.add.at(tau, (nxt_city.ravel(), tours.ravel()), dep)
        history.append(best)
    return best, best_tour, np.array(history)


# --------------------------------------------------------------------- GA ---


def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.choice(n, 2, replace=False))
    child = -np.ones(n, int)
    child[a:b + 1] = p1[a:b + 1]
    used = np.zeros(n, bool)
    used[p1[a:b + 1]] = True
    order = np.concatenate((p2[b + 1:], p2[:b + 1]))
    rest = order[~used[order]]
    pos = np.concatenate((np.arange(b + 1, n), np.arange(0, a)))
    child[pos] = rest
    return child


def run_ga(dist, pop_size, n_gen, cx_rate, mut_rate, rng, tourn_k=3, elite=2):
    n = len(dist)
    pop = np.array([rng.permutation(n) for _ in range(pop_size)])
    best, best_tour, history = np.inf, None, []

    def fitness(p):
        return dist[p, np.roll(p, -1, axis=1)].sum(axis=1)

    for _ in range(n_gen):
        fit = fitness(pop)
        i = fit.argmin()
        if fit[i] < best:
            best, best_tour = fit[i], pop[i].copy()
        history.append(best)

        new = [pop[j].copy() for j in np.argsort(fit)[:elite]]  # elitism
        while len(new) < pop_size:
            ids = rng.integers(0, pop_size, (2, tourn_k))  # tournament selection
            p1 = pop[ids[0][fit[ids[0]].argmin()]]
            p2 = pop[ids[1][fit[ids[1]].argmin()]]
            child = order_crossover(p1, p2, rng) if rng.random() < cx_rate else p1.copy()
            if rng.random() < mut_rate:  # inversion mutation
                a, b = sorted(rng.choice(n, 2, replace=False))
                child[a:b + 1] = child[a:b + 1][::-1]
            new.append(child)
        pop = np.array(new)

    fit = fitness(pop)
    i = fit.argmin()
    if fit[i] < best:
        best, best_tour = fit[i], pop[i].copy()
    history[-1] = best
    return best, best_tour, np.array(history)


# --------------------------------------------------------------- figures ---

COL = {"ACO": "#d95f02", "GA": "#1b9e77"}


def fig_convergence(hist):
    fig = go.Figure()
    for name, h in hist.items():
        m, s = h.mean(0), h.std(0)
        x = np.arange(1, len(m) + 1)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[m + s, (m - s)[::-1]],
                                 fill="toself", fillcolor=COL[name], opacity=0.15,
                                 line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=m, name=name, line=dict(color=COL[name], width=2)))
    fig.update_layout(title="Convergence (mean ± std over runs)", xaxis_title="Iteration / generation",
                      yaxis_title="Best tour length", margin=dict(t=50, b=40), template="plotly_white")
    return fig


def fig_box(final):
    fig = go.Figure()
    for name, v in final.items():
        fig.add_trace(go.Box(y=v, name=name, marker_color=COL[name], boxpoints="all", jitter=0.4))
    fig.update_layout(title="Final tour length per run", yaxis_title="Tour length",
                      showlegend=False, margin=dict(t=50, b=40), template="plotly_white")
    return fig


def fig_time(times):
    fig = go.Figure(go.Bar(x=list(times), y=[np.mean(v) for v in times.values()],
                           error_y=dict(type="data", array=[np.std(v) for v in times.values()]),
                           marker_color=[COL[k] for k in times]))
    fig.update_layout(title="Runtime per run (s)", yaxis_title="Seconds",
                      margin=dict(t=50, b=40), template="plotly_white")
    return fig


def fig_tour(cities, tour, name, length):
    t = np.r_[tour, tour[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cities[t, 0], y=cities[t, 1], mode="lines",
                             line=dict(color=COL[name], width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=cities[:, 0], y=cities[:, 1], mode="markers",
                             marker=dict(color="black", size=7), text=[f"City {i}" for i in range(len(cities))]))
    fig.update_layout(title=f"Best {name} tour (length {length:.1f})", showlegend=False,
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      margin=dict(t=50, b=10), template="plotly_white")
    return fig


def fig_cities(cities):
    fig = go.Figure(go.Scatter(x=cities[:, 0], y=cities[:, 1], mode="markers",
                               marker=dict(size=7, color="black")))
    fig.update_layout(title="Cities (press Run)", xaxis=dict(visible=False),
                      yaxis=dict(visible=False, scaleanchor="x"), template="plotly_white",
                      margin=dict(t=50, b=10))
    return fig


# ------------------------------------------------------------------- app ---


def num(id_, label, value, step=1, minv=None, maxv=None):
    return html.Div([html.Label(label, style={"fontSize": "13px"}),
                     dcc.Input(id=id_, type="number", value=value, step=step, min=minv, max=maxv,
                               debounce=False, style={"width": "100%", "marginBottom": "8px"})])


app = Dash(__name__)
app.title = "ACO vs GA on TSP"
server = app.server  # exposed for gunicorn (deployment)

sidebar = html.Div([
    html.H3("Problem"),
    num("n-cities", "Number of cities", 30, 1, 5, 200),
    num("seed", "Instance seed", 42, 1),
    num("runs", "Independent runs", 10, 1, 2, 50),
    html.H3("Shared budget"),
    num("pop", "Ants (ACO) / population (GA)", 50, 1, 5, 500),
    num("iters", "Iterations / generations", 100, 1, 5, 1000),
    html.H3("ACO", style={"color": COL["ACO"]}),
    num("alpha", "alpha (pheromone weight)", 1.0, "any", 0),
    num("beta", "beta (heuristic weight)", 3.0, "any", 0),
    num("rho", "rho (evaporation rate)", 0.5, "any", 0.01, 0.99),
    num("Q", "Q (deposit constant)", 100, "any", 0),
    html.H3("GA", style={"color": COL["GA"]}),
    num("cx", "Crossover rate", 0.9, "any", 0, 1),
    num("mut", "Mutation rate", 0.2, "any", 0, 1),
    html.Button("Run comparison", id="run", n_clicks=0,
                style={"width": "100%", "padding": "10px", "fontWeight": "bold"}),
], style={"width": "250px", "padding": "15px", "background": "#f4f4f4", "overflowY": "auto",
          "height": "100vh", "position": "sticky", "top": 0, "boxSizing": "border-box"})

main = html.Div([
    html.H2("Ant Colony Optimization vs Genetic Algorithm: Travelling Salesman Problem"),
    html.P("Both algorithms get the same number of tour evaluations (population × iterations)."),
    dcc.Loading(html.Div([
        html.Div(id="summary"),
        html.Div([dcc.Graph(id="g-conv", style={"width": "50%"}),
                  dcc.Graph(id="g-box", style={"width": "50%"})], style={"display": "flex"}),
        html.Div([dcc.Graph(id="g-aco", style={"width": "33%"}),
                  dcc.Graph(id="g-ga", style={"width": "33%"}),
                  dcc.Graph(id="g-time", style={"width": "34%"})], style={"display": "flex"}),
    ])),
], style={"flex": 1, "padding": "15px", "minWidth": 0})

app.layout = html.Div([sidebar, main], style={"display": "flex", "fontFamily": "sans-serif"})



def _compute(n_clicks, n, seed, runs, pop, iters, alpha, beta, rho, Q, cx, mut):
    n, seed, runs, pop, iters = int(n or 30), int(seed or 0), int(runs or 10), int(pop or 50), int(iters or 100)
    d = lambda v, default: default if v is None else v
    alpha, beta, rho, Q = d(alpha, 1.0), d(beta, 3.0), min(max(d(rho, 0.5), 0.01), 0.99), d(Q, 100)
    cx, mut = min(max(d(cx, 0.9), 0), 1), min(max(d(mut, 0.2), 0), 1)
    cities = make_cities(n, seed)
    if not n_clicks:
        empty = go.Figure().update_layout(template="plotly_white")
        return "Set parameters and press Run.", empty, empty, fig_cities(cities), fig_cities(cities), empty

    dist = dist_matrix(cities)
    hist = {"ACO": [], "GA": []}
    final = {"ACO": [], "GA": []}
    times = {"ACO": [], "GA": []}
    best_tour = {"ACO": (np.inf, None), "GA": (np.inf, None)}

    for r in range(runs):
        for name in ("ACO", "GA"):
            rng = np.random.default_rng(1000 * seed + r)
            t0 = time.perf_counter()
            if name == "ACO":
                L, tour, h = run_aco(dist, pop, iters, alpha, beta, rho, Q, rng)
            else:
                L, tour, h = run_ga(dist, pop, iters, cx, mut, rng)
            times[name].append(time.perf_counter() - t0)
            hist[name].append(h)
            final[name].append(L)
            if L < best_tour[name][0]:
                best_tour[name] = (L, tour)

    hist = {k: np.array(v) for k, v in hist.items()}

    rows = []
    for name in ("ACO", "GA"):
        f = np.array(final[name])
        # first iteration where the mean curve is within 1% of its final value
        m = hist[name].mean(0)
        conv_it = int(np.argmax(m <= m[-1] * 1.01)) + 1
        rows.append({"Algorithm": name, "Best": round(f.min(), 2), "Mean": round(f.mean(), 2),
                     "Worst": round(f.max(), 2), "Std": round(f.std(), 2),
                     "Iter to within 1% of final": conv_it, "Avg time (s)": round(np.mean(times[name]), 2)})
    p = mannwhitneyu(final["ACO"], final["GA"], alternative="two-sided").pvalue
    winner = min(rows, key=lambda r: r["Mean"])["Algorithm"]
    verdict = (f"Wilcoxon rank-sum (Mann-Whitney U) p = {p:.4f}: "
               + (f"the difference is statistically significant (α = 0.05), {winner} has the lower mean."
                  if p < 0.05 else "no statistically significant difference at α = 0.05."))
    summary = html.Div([
        dash_table.DataTable(rows, [{"name": c, "id": c} for c in rows[0]],
                             style_header={"fontWeight": "bold"}, style_cell={"textAlign": "center"}),
        html.P(verdict, style={"fontWeight": "bold", "marginTop": "8px"}),
    ])
    return (summary, fig_convergence(hist), fig_box(final),
            fig_tour(cities, best_tour["ACO"][1], "ACO", best_tour["ACO"][0]),
            fig_tour(cities, best_tour["GA"][1], "GA", best_tour["GA"][0]),
            fig_time(times))


@app.callback(
    Output("summary", "children"), Output("g-conv", "figure"), Output("g-box", "figure"),
    Output("g-aco", "figure"), Output("g-ga", "figure"), Output("g-time", "figure"),
    Input("run", "n_clicks"),
    State("n-cities", "value"), State("seed", "value"), State("runs", "value"),
    State("pop", "value"), State("iters", "value"),
    State("alpha", "value"), State("beta", "value"), State("rho", "value"), State("Q", "value"),
    State("cx", "value"), State("mut", "value"),
)
def run(*args):
    """Runs the comparison; if anything fails, the error is printed on the page."""
    try:
        return _compute(*args)
    except Exception:
        import traceback
        msg = html.Div([
            html.H4("Something went wrong. Please send a screenshot of this box:", style={"color": "crimson"}),
            html.Pre(traceback.format_exc(), style={"whiteSpace": "pre-wrap", "background": "#fee", "padding": "8px"}),
        ])
        empty = go.Figure().update_layout(template="plotly_white")
        return msg, empty, empty, empty, empty, empty


if __name__ == "__main__":
    app.run(debug=True)  # debug=True shows callback errors in the browser (bottom-right)
