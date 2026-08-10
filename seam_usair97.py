# =========================
# INSTALL
# =========================
!pip install torch torchvision torchaudio -q
!pip install torch-geometric -q
!pip install networkx gensim scikit-learn tqdm -q

# =========================
# IMPORTS
# =========================
import networkx as nx
import numpy as np
import random
import torch
import torch.nn as nn
from torch.optim import Adam
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_sort_pool
from gensim.models import Word2Vec
from sklearn.metrics import roc_auc_score

# Import the new recommended aggregation layer
from torch_geometric.nn.aggr import SortAggregation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# CONFIG
# =========================
NUM_SAMPLES = 1000
POS_SAMPLES = NUM_SAMPLES // 2
NEG_SAMPLES = NUM_SAMPLES // 2

HOP = 1
EMB_DIM = 64
EPOCHS = 100
LR = 0.002
K_SORT = 30

# =========================
# LOAD GRAPH
# =========================
!wget -q https://nrvis.com/download/data/inf/inf-USAir97.zip
!unzip -oq inf-USAir97.zip

G_full = nx.read_edgelist("inf-USAir97.mtx", nodetype=int, comments='%', data=False)
G_full = nx.convert_node_labels_to_integers(G_full)

# =========================
# EDGE SPLIT (NO LEAKAGE)
# =========================
edges = list(G_full.edges())
random.shuffle(edges)

split = int(0.9 * len(edges))
train_edges = edges[split:]

G_train = nx.Graph()
G_train.add_nodes_from(G_full.nodes())
G_train.add_edges_from(train_edges)

# =========================
# NODE2VEC (TRAIN GRAPH ONLY)
# =========================
def generate_walks(G, num_walks=10, walk_length=80):
    walks = []
    nodes = list(G.nodes())
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = [str(node)]
            cur = node
            for _ in range(walk_length):
                nbrs = list(G.neighbors(cur))
                if not nbrs:
                    break
                cur = random.choice(nbrs)
                walk.append(str(cur))
            walks.append(walk)
    return walks

walks = generate_walks(G_train)
w2v = Word2Vec(walks, vector_size=EMB_DIM, window=5, min_count=0, sg=1)
emb = {int(k): w2v.wv[k] for k in w2v.wv.index_to_key}

# =========================
# FIND TRIANGLES (FULL GRAPH)
# =========================
def get_triangles(G):
    tri = []
    for u in G.nodes():
        nbrs = list(G.neighbors(u))
        for v in nbrs:
            for w in nbrs:
                if v < w and G.has_edge(v, w):
                    tri.append([u, v, w])
    return tri

all_triangles = get_triangles(G_full)

# =========================
# POSITIVE (REMOVE EDGE → REAL TASK)
# =========================
def sample_positive():
    samples = []
    random.shuffle(all_triangles)

    for tri in all_triangles:
        u,v,w = tri
        edges = [(u,v),(u,w),(v,w)]
        e = random.choice(edges)

        if G_train.has_edge(*e):
            G_train.remove_edge(*e)   # 🔥 KEY FIX
            samples.append(tri)

        if len(samples) >= POS_SAMPLES:
            break

    return samples

# =========================
# NEGATIVE (HARD NEGATIVES)
# =========================
def sample_negative():
    nodes = list(G_full.nodes())
    neg = []

    while len(neg) < NEG_SAMPLES:
        tri = random.sample(nodes, 3)

        edges = sum([
            G_full.has_edge(tri[0], tri[1]),
            G_full.has_edge(tri[0], tri[2]),
            G_full.has_edge(tri[1], tri[2])
        ])

        if edges == 2:   # 🔥 only open triangles (hard!)
            neg.append(tri)

    return neg

# =========================
# SUBGRAPH
# =========================
def extract_subgraph(G, nodes):
    sub = set(nodes)
    for n in nodes:
        sub.update(G.neighbors(n))
    return G.subgraph(sub).copy()

# =========================
# BUILD DATA
# =========================
def build_data(sample, label):
    tri = sample
    subG = extract_subgraph(G_train, tri)

    nodes = list(subG.nodes())
    idx = {n:i for i,n in enumerate(nodes)}

    k = 3
    s = len(nodes)

    X = np.array([emb.get(n, np.zeros(EMB_DIM)) for n in nodes])

    H = np.zeros((s, k))
    for i,n in enumerate(tri):
        if n in idx:
            H[idx[n], i] = 1

    L = np.zeros((s, k))
    for i,n in enumerate(nodes):
        for j,m in enumerate(tri):
            try:
                L[i,j] = nx.shortest_path_length(subG, n, m)
            except:
                L[i,j] = 10

    X = np.concatenate([X, H, L], axis=1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)

    edges = []
    for u,v in subG.edges():
        edges.append([idx[u], idx[v]])
        edges.append([idx[v], idx[u]])

    if len(edges) == 0:
        return None

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    x = torch.tensor(X, dtype=torch.float)

    return Data(x=x, edge_index=edge_index), torch.tensor([label], dtype=torch.float)

# =========================
# DATASET
# =========================
print("Sampling...")
pos = sample_positive()
neg = sample_negative()

samples = pos + neg
labels = [1]*len(pos) + [0]*len(neg)

combined = list(zip(samples, labels))
random.shuffle(combined)

split = int(0.9 * len(combined))
train_set = combined[:split]
train_set = [d for d in train_set if d]
val_set = combined[split:]

train_data = [build_data(x[0], x[1]) for x in train_set]
train_data = [d for d in train_data if d]

val_data = [build_data(x[0], x[1]) for x in val_set]
val_data = [d for d in val_data if d]

# =========================
# MODEL
# =========================
class SEAM(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, 64)

        # Using SortAggregation as recommended
        self.sort_pool = SortAggregation(k=K_SORT)
        self.fc1 = nn.Linear(64*K_SORT, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        x = torch.relu(self.conv3(x, edge_index))

        # Replace global_sort_pool with SortAggregation
        x = self.sort_pool(x, batch)
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))

        return x

model = SEAM(EMB_DIM + 6).to(device)

# =========================
# TRAIN
# =========================
opt = Adam(model.parameters(), lr=LR)
loss_fn = nn.BCELoss()

for epoch in range(EPOCHS+1):
    total = 0
    for d,y in train_data:
        batch = Batch.from_data_list([d]).to(device)
        y = y.to(device).unsqueeze(1)

        opt.zero_grad()
        out = model(batch)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()

        total += loss.item()

    print(f"Epoch {epoch} Loss {total:.4f}")

# =========================
# EVAL
# =========================
y_true, y_pred = [], []

with torch.no_grad():
    for d,y in val_data:
        batch = Batch.from_data_list([d]).to(device)
        out = model(batch)

        y_true.append(y.item())
        y_pred.append(out.item())

auc = roc_auc_score(y_true, y_pred)

print("\n FINAL AUC:", auc)
