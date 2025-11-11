import os
import time
import dgl
import torch
import shutil
import random
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dgl.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_writable(path, overwrite=True):
    if not os.path.exists(path):
        os.makedirs(path)
    elif overwrite:
        shutil.rmtree(path)
        os.makedirs(path)
    else:
        pass
        

# Calculation of evaluation metrics
def evaluat_metrics(output, label):
    TP = 0
    FP = 0
    TN = 0
    FN = 0

    pre_y = (torch.sigmoid(output) > 0.5).numpy()
    truth_y = label.numpy()
    N, C = pre_y.shape

    for i in range(N):
        for j in range(C):
            if pre_y[i][j] == truth_y[i][j]:
                if truth_y[i][j] == 1:
                    TP += 1
                else:
                    TN += 1
            elif truth_y[i][j] == 1:
                FN += 1
            elif truth_y[i][j] == 0:
                FP += 1

        # Accuracy = (TP + TN) / (N*C + 1e-10)
        Precision = TP / (TP + FP + 1e-10)
        Recall = TP / (TP + FN + 1e-10)
        F1_score = 2 * Precision * Recall / (Precision + Recall + 1e-10)

    return F1_score


# Data splitting by BFS
def get_bfs_sub_graph(ppi_list, node_num, node_to_edge_index, sub_graph_size):
    candiate_node = []
    selected_edge_index = []
    selected_node = []

    random_node = random.randint(0, node_num - 1)
    while len(node_to_edge_index[random_node]) > 20:
        random_node = random.randint(0, node_num - 1)
    candiate_node.append(random_node)

    while len(selected_edge_index) < sub_graph_size:
        cur_node = candiate_node.pop(0)
        selected_node.append(cur_node)

        for edge_index in node_to_edge_index[cur_node]:
            if edge_index not in selected_edge_index:
                selected_edge_index.append(edge_index)

                end_node = -1
                if ppi_list[edge_index][0] == cur_node:
                    end_node = ppi_list[edge_index][1]
                else:
                    end_node = ppi_list[edge_index][0]

                if end_node not in selected_node and end_node not in candiate_node:
                    candiate_node.append(end_node)
            else:
                continue

    # node_list = candiate_node + selected_node

    return selected_edge_index


# Data splitting by DFS
def get_dfs_sub_graph(ppi_list, node_num, node_to_edge_index, sub_graph_size):
    stack = []
    selected_edge_index = []
    selected_node = []

    random_node = random.randint(0, node_num - 1)
    while len(node_to_edge_index[random_node]) > 20:
        random_node = random.randint(0, node_num - 1)
    stack.append(random_node)

    while len(selected_edge_index) < sub_graph_size:
        cur_node = stack[-1]

        if cur_node in selected_node:
            flag = True

            for edge_index in node_to_edge_index[cur_node]:
                if flag:
                    end_node = -1

                    if ppi_list[edge_index][0] == cur_node:
                        end_node = ppi_list[edge_index][1]
                    else:
                        end_node = ppi_list[edge_index][0]

                    if end_node in selected_node:
                        continue
                    else:
                        stack.append(end_node)
                        flag = False
                else:
                    break

            if flag:
                stack.pop()
            continue

        else:
            selected_node.append(cur_node)

            for edge_index in node_to_edge_index[cur_node]:
                if edge_index not in selected_edge_index:
                    selected_edge_index.append(edge_index)

    return selected_edge_index


class MultiLabelFocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0):
        super(MultiLabelFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        return F_loss.mean()


def compute_cooccurrence_matrix(labels):
    labels = labels.astype(int)
    num_classes = labels.shape[1]
    co_matrix = np.zeros((num_classes, num_classes), dtype=float)

    label_prob = np.sum(labels, axis=0) / labels.shape[0]

    for i in range(num_classes):
        for j in range(num_classes):
            co_matrix[i, j] = np.sum(labels[:, i] & labels[:, j]) / labels.shape[0]

    # Calculate the conditional probability p(i, j) / p(i)
    for i in range(num_classes):
        if label_prob[i] > 0:
            co_matrix[i, :] /= label_prob[i]

    co_matrix_sym = (co_matrix + co_matrix.T)/2

    np.fill_diagonal(co_matrix_sym, 0.0)

    return co_matrix_sym/co_matrix_sym.sum()


def construct_H2_edges(node_number, edge_index, labels, index, param):
    node_topo_label = compute_label_topo_label(edge_index, labels, index)

    adj = torch.zeros(size=(node_number, node_number), dtype=torch.float32)
    edges = torch.tensor(edge_index, dtype=torch.int64).t().contiguous()

    adj[edges[0], edges[1]] = 1
    adj[edges[1], edges[0]] = 1

    adj_sparse = adj.to_sparse()

    # Calculate the second-order adjacency matrix.
    adj_2_sparse = torch.sparse.mm(adj_sparse, adj_sparse)
    adj_2 = adj_2_sparse.to_dense()

    # Remove the edges present in the original ppi graph.
    adj_2 = torch.clamp(adj_2 - adj, min=0)

    adj_2.fill_diagonal_(0)

    H2_cand_edges_prob = compute_sample_prob(adj_2, node_topo_label, param["alpha"])
    H2_edges = sample_edges_from_score(H2_cand_edges_prob, param['rho'])

    H2_edges_index = torch.nonzero(H2_edges, as_tuple=False).tolist()

    return H2_edges_index


def compute_label_topo_label(edge_index, edge_labels, train_index):
    edge_index = torch.tensor(edge_index).reshape(-1, 2).T.to(edge_labels.device)

    # Select only the edges in the training set.
    edge_index_train = edge_index[:, train_index]
    edge_labels_train = edge_labels[train_index]

    edge_index_train, edge_labels_train = to_undirected(edge_index_train, edge_labels_train)

    num_nodes = edge_index.max().item() + 1
    num_class = edge_labels_train.shape[1]
    node_per_label = torch.zeros(num_nodes, num_class).to(edge_labels_train.device)
    node_per_label.index_add_(0, edge_index_train[0], edge_labels_train.float())

    node_sum_deg = node_per_label.sum(dim=1)
    node_sum_deg[node_sum_deg == 0] = 1
    node_topo_label = node_per_label / node_sum_deg.view(-1, 1)

    return F.softmax(node_topo_label, dim=1)


def to_undirected(edge_index, edge_labels):
    reversed_edge_index = edge_index[[1, 0]].to(edge_labels.device)
    edge_index_undirected = torch.cat([edge_index, reversed_edge_index], dim=1)

    edge_labels_undirected = torch.cat([edge_labels, edge_labels], dim=0)

    return edge_index_undirected, edge_labels_undirected


def compute_sample_prob(adj_2, node_topo_label, alpha=0.5):
    """
    Fuse structural strength and label semantic similarity to score and select similar edges.
    Args:
        adj_2: torch.Tensor(N, N), A^2 - A
        node_topo_label: torch.Tensor(N, C), The label distribution vector for each label.
        alpha: Control the weighting parameter between structural and semantic similarity. (0 ~ 1)

    Returns: score_matrix: torch.Tensor(N, N)
    """

    adj_2 = adj_2.clone().float()

    mask = adj_2 > 0
    if mask.sum() > 0:
        max_val = adj_2[mask].max()
        min_val = adj_2[mask].min()
        if max_val > min_val:
            adj_2[mask] = (adj_2[mask] - min_val) / (max_val - min_val)
        else:
            adj_2[mask] = 1.0

    else:
        return torch.zeros_like(adj_2)

    cos_sim = F.cosine_similarity(node_topo_label.unsqueeze(0), node_topo_label.unsqueeze(1), dim=-1).to(adj_2.device)
    cos_sim = (cos_sim + 1) / 2

    score_matrix = alpha * adj_2 + (1 - alpha) * cos_sim

    score_matrix = score_matrix * mask

    return score_matrix.to(node_topo_label.device)


def sample_edges_from_score(score_matrix, ratio):
    score_np = score_matrix.cpu().numpy()
    mask = score_np > 0
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return torch.zeros_like(score_matrix)

    scores = score_np[mask]
    probs = scores / (np.sum(scores) + 1e-8)

    num_sample = int(len(coords) * ratio)
    sampled_indices = np.random.choice(len(coords), num_sample, replace=False, p=probs)
    sampled_coords = coords[sampled_indices]

    sampled_mask = torch.zeros_like(score_matrix).to(score_matrix.device)
    for i, j in sampled_coords:
        sampled_mask[i, j] = 1.0

    return sampled_mask


def show_time():
    timestamp = time.time()
    local_time = time.localtime(timestamp)
    cur_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)

    return cur_time
