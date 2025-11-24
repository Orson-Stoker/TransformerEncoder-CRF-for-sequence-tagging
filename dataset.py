from torch.utils.data import Dataset,DataLoader
from collections import Counter
from tqdm import tqdm
import time,torch
import os

class Vocabulary:
    def __init__(self,text_path=r"data\train_corpus.txt"):
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}

        self.tag2idx={"B-PER":1,"I-PER":2,
                      "B-LOC":3,"I-LOC":4,
                      "B-ORG":5,"I-ORG":6,
                      "O":0}
        
        self.idx2tag={1:"B-PER",2:"I-PER",
                      3:"B-LOC",4:"I-LOC",
                      5:"B-ORG",6:"I-ORG",
                      0:"O"}
        
        self.word_count = Counter()
        print("building index for vocabulary...")
        with open(text_path,'r',encoding="utf-8") as file:
            for line in file:
                 sentence=line.strip()
                 self.word_count.update(sentence.split())

        idx = 2
        for word, count in self.word_count.items():
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

        print(f"Loading {len(self.word2idx)} tokens in total from {text_path}")

    def __len__(self):
         return len(self.word2idx)      

    def sequence_encode(self,sentence):
        return [self.word2idx.get(word, 1) for word in sentence.split()]
       
    def label_encode(self,label):
        return [self.tag2idx.get(tag, 7) for tag in label.split()]
    
    

class SequenceDataset(Dataset):
    def __init__(self,data_type):

        
        self.vocab=Vocabulary()
        self.corpus_path=os.path.join("data",data_type+"_corpus.txt")
        self.label_path=os.path.join("data",data_type+"_label.txt")

        self.sequences=[]
        self.labels=[]

        with open(self.corpus_path,'r',encoding="utf-8") as file:
            for line in file:
                sentence=line.strip()
                self.sequences.append(self.vocab.sequence_encode(sentence))
        
        with open(self.label_path,'r',encoding="utf-8") as file:
             for line in file:
                label=line.strip()
                self.labels.append(self.vocab.label_encode(label))


    def __getitem__(self, index):
        
        return {
                'input_ids': torch.tensor(self.sequences[index], dtype=torch.long),
                'labels': torch.tensor(self.labels[index], dtype=torch.long),
                'sequence_length': len(self.sequences[index])
            }
     
    def __len__(self):
        return len(self.labels)


def collate_fn(batch):
    pad_token_id=0
    label_pad_id=-100
        
    sequences = [item['input_ids'] for item in batch]
    label_sequences = [item['labels'] for item in batch]
    sequence_lengths = [item['sequence_length'] for item in batch]

        
    batch_max_length = max(sequence_lengths)

    padded_sequences = []
    padded_labels = []
    attention_masks = []  

    for seq, label, seq_len in zip(sequences, label_sequences, sequence_lengths):
        pad_len = batch_max_length - seq_len
        padded_seq = torch.cat([seq, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        padded_label = torch.cat([label, torch.full((pad_len,), label_pad_id, dtype=torch.long)])
 
        attention_mask = torch.cat([
                    torch.ones(seq_len, dtype=torch.long),    
                    torch.zeros(pad_len, dtype=torch.long)    
                ])
            
        padded_sequences.append(padded_seq)
        padded_labels.append(padded_label)
        attention_masks.append(attention_mask)

    return {
            'input_ids': torch.stack(padded_sequences),
            'labels': torch.stack(padded_labels),
            'attention_masks': torch.stack(attention_masks)  
        }



