import sys, numpy as np, torch, torch.nn as nn, yaml
sys.path.insert(0, '.')
from src.data import CITIES, download_weather, make_features
from src.graph import build_adjacency
from src.model import GraphCastLite, PlainMLP

cfg = yaml.safe_load(open('config.yaml'))
df = download_weather(cfg['data']['start_date'], cfg['data']['end_date'], cfg['data']['cache_path'])
X, y, cities = make_features(df)
dates = np.sort(df['date'].unique())[:-1]
split = int(np.searchsorted(dates, np.datetime64(cfg['data']['train_end'])))
mean = X[:split].reshape(-1,5).mean(0); std = X[:split].reshape(-1,5).std(0)+1e-6
Xn = (X-mean)/std
adj = torch.tensor(build_adjacency(CITIES), dtype=torch.float32)

def train_eval(model, name, epochs=50):
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    Xtr = torch.tensor(Xn[:split]); ytr = torch.tensor(y[:split]); Xte = torch.tensor(Xn[split:])
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 32):
            idx = perm[i:i+32]; opt.zero_grad()
            loss = loss_fn(model(Xtr[idx], adj), ytr[idx]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): pred = model(Xte, adj).numpy()
    rmse = float(np.sqrt(np.mean((pred - y[split:])**2)))
    print(f"{name}: RMSE = {rmse:.4f} °C"); return rmse

torch.manual_seed(42)
train_eval(PlainMLP(5,64,0.1), "MLP (no graph)")
train_eval(GraphCastLite(5,64,3,0.1), "GraphCast-Lite (graph)")
print("If GNN < MLP → graph helps ✅  If GNN > MLP → need tuning (Step 4B)")