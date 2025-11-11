import dgl
import numpy as np
from utils import MultiLabelFocalLoss, compute_cooccurrence_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.pytorch import GraphConv, HeteroGraphConv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GCN_Encoder(nn.Module):
    def __init__(self, param, data_loader):
        super(GCN_Encoder, self).__init__()
        
        self.data_loader = data_loader
        self.num_layers = param['prot_num_layers']
        self.dropout = nn.Dropout(param['dropout_ratio'])
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.fc = nn.ModuleList()

        self.norms.append(nn.BatchNorm1d(param['prot_hidden_dim']))
        self.fc.append(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']))
        self.layers.append(HeteroGraphConv({'SEQ' : GraphConv(param['input_dim'], param['prot_hidden_dim']), 
                                            'STR_KNN' : GraphConv(param['input_dim'], param['prot_hidden_dim']), 
                                            'STR_DIS' : GraphConv(param['input_dim'], param['prot_hidden_dim'])}, aggregate='sum'))

        for i in range(self.num_layers - 1):
            self.norms.append(nn.BatchNorm1d(param['prot_hidden_dim']))
            self.fc.append(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']))
            self.layers.append(HeteroGraphConv({'SEQ' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                                'STR_KNN' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                                'STR_DIS' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim'])}, aggregate='sum'))

    def forward(self, vq_layer):

        prot_embed_list = []

        for iter, batch_graph in enumerate(self.data_loader):

            batch_graph.to(device)
            h = self.encoding(batch_graph)
            z, _, _ = vq_layer(h)
            batch_graph.ndata['h'] = torch.cat([h, z], dim=-1)
            prot_embed = dgl.mean_nodes(batch_graph, 'h').detach().cpu()
            prot_embed_list.append(prot_embed)

        return torch.cat(prot_embed_list, dim=0)

    def encoding(self, batch_graph):

        x = batch_graph.ndata['x']

        for l, layer in enumerate(self.layers):
            x = layer(batch_graph, {'amino_acid': x})
            x = self.norms[l](F.relu(self.fc[l](x['amino_acid'])))
            if l != self.num_layers - 1:
                x = self.dropout(x)

        return x
        

class GCN_Decoder(nn.Module):
    def __init__(self, param):
        super(GCN_Decoder, self).__init__()
        
        self.num_layers = param['prot_num_layers']
        self.dropout = nn.Dropout(param['dropout_ratio'])
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.fc = nn.ModuleList()

        for i in range(self.num_layers - 1):
            self.norms.append(nn.BatchNorm1d(param['prot_hidden_dim']))
            self.fc.append(nn.Linear(param['prot_hidden_dim'], param['prot_hidden_dim']))
            self.layers.append(HeteroGraphConv({'SEQ' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                                'STR_KNN' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                                'STR_DIS' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim'])}, aggregate='sum'))

        self.fc.append(nn.Linear(param['prot_hidden_dim'], param['input_dim']))
        self.layers.append(HeteroGraphConv({'SEQ' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                            'STR_KNN' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim']), 
                                            'STR_DIS' : GraphConv(param['prot_hidden_dim'], param['prot_hidden_dim'])}, aggregate='sum'))

    def decoding(self, batch_graph, x):

        for l, layer in enumerate(self.layers):
            x = layer(batch_graph, {'amino_acid': x})
            x = self.fc[l](x['amino_acid'])

            if l != self.num_layers - 1:
                x = self.dropout(self.norms[l](F.relu(x)))
            else:
                pass

        return x


class CodeBook(nn.Module):
    def __init__(self, param, data_loader):
        super(CodeBook, self).__init__()

        self.param = param

        self.Protein_Encoder = GCN_Encoder(param, data_loader)
        self.Protein_Decoder = GCN_Decoder(param)

        self.vq_layer = VectorQuantizer(param['prot_hidden_dim'], param['num_embeddings'], param['commitment_cost'])

    def forward(self, batch_graph):
        z = self.Protein_Encoder.encoding(batch_graph)
        e, e_q_loss, encoding_indices = self.vq_layer(z)

        x_recon = self.Protein_Decoder.decoding(batch_graph, e)
        recon_loss = F.mse_loss(x_recon, batch_graph.ndata['x'])

        mask = torch.bernoulli(torch.full(size=(self.param['num_embeddings'],), fill_value=self.param['mask_ratio'])).bool().to(device)
        mask_index = mask[encoding_indices]
        e[mask_index] = 0.0

        x_mask_recon = self.Protein_Decoder.decoding(batch_graph, e)

        x = F.normalize(x_mask_recon[mask_index], p=2, dim=-1, eps=1e-12)
        y = F.normalize(batch_graph.ndata['x'][mask_index], p=2, dim=-1, eps=1e-12)
        mask_loss = ((1 - (x * y).sum(dim=-1)).pow_(self.param['sce_scale']))
        
        return z, e, e_q_loss, recon_loss, mask_loss.sum() / (mask_loss.shape[0] + 1e-12)


class VectorQuantizer(nn.Module):
    """
    VQ-VAE layer: Input any tensor to be quantized. 
    Args:
        embedding_dim (int): the dimensionality of the tensors in the
        quantized space. Inputs to the modules must be in this format as well.
        num_embeddings (int): the number of vectors in the quantized space.
        commitment_cost (float): scalar which controls the weighting of the loss terms.
    """
    def __init__(self, embedding_dim, num_embeddings, commitment_cost):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        # initialize embeddings
        self.embeddings = nn.Embedding(self.num_embeddings, self.embedding_dim)
        
    def forward(self, x):    
        x = F.normalize(x, p=2, dim=-1)
        encoding_indices = self.get_code_indices(x)
        quantized = self.quantize(encoding_indices)

        q_latent_loss = F.mse_loss(quantized, x.detach())
        e_latent_loss = F.mse_loss(x, quantized.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # Straight Through Estimator
        quantized = x + (quantized - x).detach().contiguous()

        return quantized, loss, encoding_indices
    
    def get_code_indices(self, x):

        distances = (
            torch.sum(x ** 2, dim=-1, keepdim=True) +
            torch.sum(F.normalize(self.embeddings.weight, p=2, dim=-1) ** 2, dim=1) -
            2. * torch.matmul(x, F.normalize(self.embeddings.weight.t(), p=2, dim=0))
        )
        
        encoding_indices = torch.argmin(distances, dim=1)
        
        return encoding_indices
    
    def quantize(self, encoding_indices):
        """Returns embedding tensor for a batch of indices."""
        return F.normalize(self.embeddings(encoding_indices), p=2, dim=-1)


class LabelEncoder(nn.Module):
    def __init__(self, labels, mask, hidden_dim, dropout=0.3, weight_type='sqrt'):
        super(LabelEncoder, self).__init__()
        self.n_classes = labels.shape[1]
        self.label_emb = nn.Embedding(self.n_classes, hidden_dim)
        torch.nn.init.xavier_uniform_(self.label_emb.weight)
        self.label_encoder = nn.Linear(hidden_dim, hidden_dim)

        self.cos = nn.CosineSimilarity(dim=-1)

        self.decoder1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.n_classes)
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(hidden_dim, int(hidden_dim/2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_dim/2), self.n_classes)
        )

        label_freq = labels[mask].sum(axis=0)
        if weight_type == 'dir':
            class_weights = labels.size(0) / (label_freq + 1e-9)
        elif weight_type == 'sqrt':
            class_weights = labels.size(0) / torch.sqrt(label_freq + 1e-9)
        else:
            raise Exception('weight_type error')
        alpha_weights = class_weights / class_weights.sum()
        self.focal_loss = MultiLabelFocalLoss(alpha=alpha_weights)

        self.label_cooc_mat = compute_cooccurrence_matrix(labels[mask].cpu().numpy())

    def forward(self):
        all_labels = torch.arange(self.n_classes).to(device)
        label_emb = self.label_emb(all_labels)
        label_encoded = self.label_encoder(label_emb)
        label_encoded = F.normalize(label_encoded, dim=-1)

        return label_encoded

    def lm_loss(self, x, y, label_emb):
        z_label = torch.matmul(y.float(), label_emb) / y.sum(1, keepdim=True)
        mlp_l = self.decoder1(z_label)
        loss2 = self.focal_loss(mlp_l, y.float())

        c = label_emb.size(0)
        logits = self.decoder2(label_emb)

        labels = torch.arange(c, device=label_emb.device)
        loss = F.cross_entropy(logits, labels)
        return (loss + loss2) / 2

    def coor_loss(self, class_emb):
        coor_mat = torch.from_numpy(self.label_cooc_mat).float().to(class_emb.device)
        num_classes = class_emb.shape[0]

        pairwise_distances = torch.cdist(class_emb, class_emb, p=2.0) ** 2

        coor_loss = torch.sum(coor_mat.view(-1) * pairwise_distances.view(-1))/(num_classes * num_classes)

        return coor_loss


class PPIEncoder(nn.Module):
    def __init__(self, param):
        super(PPIEncoder, self).__init__()

        self.num_layers = param['ppi_num_layers']
        self.dropout = nn.Dropout(param['dropout_ratio'])
        self.layers = nn.ModuleList()
        self.fcs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.layers.append(HeteroGraphConv({
            'similar': GraphConv(param['prot_hidden_dim'] * 2, param['ppi_hidden_dim']),
            'complement': GraphConv(param['prot_hidden_dim'] * 2, param['ppi_hidden_dim'])
        }, aggregate='sum'))
        self.norms.append(nn.BatchNorm1d(param['ppi_hidden_dim']))
        self.fcs.append(nn.Linear(param['ppi_hidden_dim'], param['ppi_hidden_dim']))

        for _ in range(self.num_layers - 1):
            self.layers.append(HeteroGraphConv({
                'similar': GraphConv(param['ppi_hidden_dim'], param['ppi_hidden_dim']),
                'complement': GraphConv(param['ppi_hidden_dim'], param['ppi_hidden_dim'])
            }, aggregate='sum'))
            self.norms.append(nn.BatchNorm1d(param['ppi_hidden_dim']))
            self.fcs.append(nn.Linear(param['ppi_hidden_dim'], param['ppi_hidden_dim']))

        self.linear = nn.Linear(param['ppi_hidden_dim'], param['ppi_hidden_dim'])
        self.fc = nn.Linear(param['ppi_hidden_dim'], param['output_dim'])

    def forward(self, g, x, ppi_list, idx):
        for l, layer in enumerate(self.layers):
            x = layer(g, {'prot': x})
            x = self.norms[l](F.relu(self.fcs[l](x['prot'])))
            if l != self.num_layers - 1:
                x = self.dropout(x)

        x = F.dropout(F.relu(self.linear(x)), p=0.3, training=self.training)

        node_id = np.array(ppi_list)[idx]
        x1 = x[node_id[:, 0]]
        x2 = x[node_id[:, 1]]

        edge_feat = torch.mul(x1, x2)
        x = self.fc(edge_feat)

        return edge_feat, x


class PPIModel(nn.Module):
    def __init__(self, params, labels, train_idx, dropout=0.5, weight_type='sqrt'):
        super(PPIModel, self).__init__()

        self.ppi_encoder = PPIEncoder(params)
        self.label_encoder = LabelEncoder(labels, train_idx, params['label_hidden_dim'], dropout, weight_type)

        self.fc = nn.Sequential(
            nn.Linear(params['ppi_hidden_dim'], int(params['ppi_hidden_dim']/2)),
            nn.Dropout(dropout),
            nn.Linear(int(params['ppi_hidden_dim']/2), params['hidden_dim'])
        )

    def forward(self, g, prot_embed, ppi_list, idx, label_input=None, mode=None):
        edge_feat, _ = self.ppi_encoder(g, prot_embed, ppi_list, idx)

        class_emb = self.label_encoder()

        if mode == 'save':
            np.save('SHS27k_edge_feat.npy', edge_feat.detach().cpu().numpy())
            np.save('SHS27k_class_emb.npy', class_emb.detach().cpu().numpy())

        output = torch.matmul(self.fc(edge_feat), self.fc(class_emb).t())

        if self.training and label_input is not None:
            lm_loss = self.label_encoder.lm_loss(edge_feat, label_input[idx], class_emb)
            coor_loss = self.label_encoder.coor_loss(class_emb)
        else:
            lm_loss, coor_loss = 0.0, 0.0

        return output, lm_loss, coor_loss

