import torch
import torch.nn as nn
import math


class CRFLayer(nn.Module):
    def __init__(self, num_tags, batch_first=True,ignore_index=-100):
        super(CRFLayer, self).__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first
        self.ignore_index= ignore_index
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
    
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))
        

        self._init_weights()
    
    def _init_weights(self):

        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        

    
    def _forward_algorithm(self, emissions, mask):

        batch_size, seq_length, num_tags = emissions.shape



        if not self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
      
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        
        for t in range(1, seq_length):
            mask_t = mask[:, t].unsqueeze(-1)
            

            alpha_expanded = alpha.unsqueeze(-1)
            emissions_expanded = emissions[:, t].unsqueeze(1)
            
            scores = alpha_expanded + self.transitions.unsqueeze(0) + emissions_expanded
            new_alpha = torch.logsumexp(scores, dim=1)
            
       
            alpha = torch.where(mask_t, new_alpha, alpha)
        

        alpha = alpha + self.end_transitions.unsqueeze(0)
        total_scores = torch.logsumexp(alpha, dim=1)
        
        return total_scores
    
    def _score_sequence(self, emissions, tags, mask):
        

        device = emissions.device
        batch_size, seq_length, num_tags = emissions.shape
        
        if not self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        score = torch.zeros(batch_size, device=emissions.device)

        first_mask = mask[:, 0]
        first_tags = tags[:, 0]
        

        valid_first = first_tags != self.ignore_index
        score[valid_first] += (self.start_transitions[first_tags[valid_first]] + 
                              emissions[torch.arange(batch_size).to(device)[valid_first], 0, first_tags[valid_first]])
        
        for t in range(1, seq_length):
            current_mask = mask[:, t]
            current_tags = tags[:, t]
            previous_tags = tags[:, t-1]
            

            valid_current = (current_mask & (current_tags != self.ignore_index) & 
                           (previous_tags != self.ignore_index))
            
            transition_score = self.transitions[previous_tags[valid_current], current_tags[valid_current]]
            emission_score = emissions[torch.arange(batch_size).to(device)[valid_current], t, current_tags[valid_current]]
            
            score[valid_current] += transition_score + emission_score
        

        seq_ends = mask.long().sum(dim=1) - 1
        last_tags = tags[torch.arange(batch_size), seq_ends]
        valid_ends = last_tags != self.ignore_index
        
        score[valid_ends] += self.end_transitions[last_tags[valid_ends]]
        
        return score
    
    def decode(self, emissions, mask):

        batch_size, seq_length, num_tags = emissions.shape
        
        if not self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        device = emissions.device
        start_transitions = self.start_transitions.to(device)
        transitions = self.transitions.to(device)
        end_transitions = self.end_transitions.to(device)
        
      
        scores = start_transitions.unsqueeze(0) + emissions[:, 0]
        history = []
        
  
        for t in range(1, seq_length):
            mask_t = mask[:, t].unsqueeze(-1)
            
            scores_expanded = scores.unsqueeze(-1)
            emissions_expanded = emissions[:, t].unsqueeze(1)
            
            current_scores = scores_expanded + transitions.unsqueeze(0) + emissions_expanded
            
            max_scores, best_previous = torch.max(current_scores, dim=1)
            scores = torch.where(mask_t, max_scores, scores)
            history.append(best_previous)
        

        scores += end_transitions.unsqueeze(0)
        best_scores, best_last_tags = torch.max(scores, dim=1)
        

        best_paths = []
        for i in range(batch_size):
            best_path = [best_last_tags[i].item()]
            
            for t in reversed(range(seq_length - 1)):
                best_previous = history[t][i, best_path[0]]
                best_path.insert(0, best_previous.item())
            
            best_paths.append(best_path)
        
        return best_paths, best_scores
    
    def forward(self, emissions, tags, mask):

        total_scores = self._forward_algorithm(emissions, mask)
        true_scores = self._score_sequence(emissions, tags, mask)
        
        loss = torch.mean(total_scores - true_scores)
        return loss