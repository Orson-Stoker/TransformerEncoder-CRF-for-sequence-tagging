from model import *
from dataset import *
from evaluate import *


class Trainer:
    def __init__(self,config_file):
        with open(config_file, 'r') as f:
            config= json.load(f)["training"]
        self.labeling_model=SequenceLabelingModel(config_file)
        self.evaluator=Evaluator()
        self.trainset=SequenceDataset(data_type='train')
        self.testset=SequenceDataset(data_type='test')
        self.log_steps=config["log_steps"]
        self.learning_rate=config["learning_rate"]
        self.batch_size=config['batch_size']
        self.epochs=config['epochs']
        self.gpu=config['gpu']



    def __call__(self):
        loss_fn=nn.CrossEntropyLoss(ignore_index=-100)
        optimizer=torch.optim.Adam(self.labeling_model.parameters(),lr=self.learning_rate)
    
        train_loader=DataLoader(dataset=self.trainset,batch_size=self.batch_size,collate_fn=collate_fn,shuffle=True)
        test_loader=DataLoader(dataset=self.testset,batch_size=self.batch_size,collate_fn=collate_fn,shuffle=True)
    
        if self.gpu==1:
            self.labeling_model=self.labeling_model.cuda()
            loss_fn=loss_fn.cuda()
        
        for epoch in range(self.epochs):
            print("------------ training turn {}-------------".format(epoch+1))
            self.labeling_model.train()
            for data in tqdm(train_loader,desc="training progress",unit="item"):
                input_ids,labels,attention_masks=data['input_ids'],data['labels'],data['attention_masks']

                if self.gpu==1:
                    input_ids=input_ids.cuda()
                    labels=labels.cuda()
                    attention_masks=attention_masks.cuda()

                loss = self.labeling_model(input_ids, attention_masks, labels)
        
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                





            total_test_loss=0
            total_valid_len=0

            all_preds = []
            all_labels = []
            all_masks = []
            print("Evaluating training turn {}:".format(epoch+1))
            self.labeling_model.eval()
            with torch.no_grad():
                for data in test_loader:
                    input_ids,labels,attention_masks=data['input_ids'],data['labels'],data['attention_masks']
                    if self.gpu==1:
                        input_ids=input_ids.cuda()
                        labels=labels.cuda()
                        attention_masks=attention_masks.cuda()

                    
                    predictions = self.labeling_model(input_ids, attention_masks)
                    max_len = attention_masks.shape[1]
                    preds_tensor = torch.zeros_like(labels)
                    
                    for i, pred_seq in enumerate(predictions):
                        seq_len = min(len(pred_seq), max_len)
                        preds_tensor[i, :seq_len] = torch.tensor(pred_seq[:seq_len], device=preds_tensor.device)
                        preds_tensor[i, seq_len:] = -100
                    

                    loss = self.labeling_model(input_ids, attention_masks, labels)
                    preds = preds_tensor

                    total_test_loss += loss.item()
                    all_preds.append(preds.cpu())
                    all_labels.append(labels.cpu())
                    all_masks.append(attention_masks.cpu())


            avg_test_loss = total_test_loss / len(self.testset)
      
            print(f"Test Loss: {avg_test_loss:.5f}")

            self.evaluator.show_metrics(all_preds, all_labels, all_masks)
                



trainer=Trainer(config_file="config.json")   
trainer()