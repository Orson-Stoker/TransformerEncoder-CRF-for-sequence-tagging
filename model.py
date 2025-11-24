import torch
import math
import json
import torch.nn as nn
from crf import CRFLayer

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, x, mask=None):
        batch_size, seq_len = x.size(0), x.size(1)

        q = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        

        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2) 
            scores = scores.masked_fill(mask == 0, -1e9)
        

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model)
        
        return self.w_o(context)

class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, dim_feedforward=2048, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):

        residual = x
        x = self.norm1(x)
        x = residual + self.dropout(self.self_attn(x, mask))
        

        residual = x
        x = self.norm2(x)
        x = residual + self.dropout(self.ffn(x))
        
        return x

class SequenceLabelingModel(nn.Module):

    def __init__(self, config_file):
        super(SequenceLabelingModel, self).__init__()
        with open(config_file, 'r') as f:
            config = json.load(f)["model"]
        
        self.config = config
        encoder_config = config["encoder"]
        
    
        self.embedding = nn.Embedding(
            config["vocab_size"], 
            encoder_config["num_hiddens"],
            padding_idx=0  
        )
        

        self.pos_encoding = PositionalEncoding(
            encoder_config["num_hiddens"], 
            dropout=0.1
        )
        

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=encoder_config["num_hiddens"],
                num_heads=encoder_config["num_heads"],
                dim_feedforward=encoder_config["ffn_num_hiddens"],
                dropout=encoder_config["dropout"],
            ) for _ in range(config["encoders_layers"])
        ])
 
   
        classifier_config = config["classifier"]
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_config["dropout1"]),
            nn.Linear(encoder_config["num_hiddens"], 
                     classifier_config["classes_num_hiddens"]),
            nn.ReLU(inplace=True),
            nn.Dropout(classifier_config["dropout2"]),
            nn.Linear(classifier_config["classes_num_hiddens"], 
                     classifier_config["num_classes"])
        )

        self.crf = CRFLayer(num_tags=classifier_config["num_classes"], batch_first=True)
        

        self._init_weights()
    
    def _init_weights(self):

        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
        if self.embedding.padding_idx is not None:
            nn.init.constant_(self.embedding.weight[self.embedding.padding_idx], 0)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self,input_ids,attention_masks,labels=None):
 
        x = self.embedding(input_ids) * math.sqrt(self.config["encoder"]["num_hiddens"])

        x = self.pos_encoding(x.transpose(0, 1)).transpose(0, 1)

        for encoder_layer in self.encoder_layers:
            x = encoder_layer(x, attention_masks)

        emissions=self.classifier(x)


        if labels is not None:

            crf_mask = attention_masks.bool()
            loss = self.crf(emissions, labels, crf_mask)
            return loss
        else:
                
            predictions, _ = self.crf.decode(emissions, attention_masks.bool())
            return predictions
        