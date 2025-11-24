from dataset import *

class Evaluator:
    def __init__(self):
        self.idx_to_label = {
            1: "B-PER", 2: "I-PER",
            3: "B-LOC", 4: "I-LOC", 
            5: "B-ORG", 6: "I-ORG",
            0: "O"
        }
    
    def extract_entities(self, labels):

        entities = []
        current_entity = None
        current_type = None
        current_start = None
        
        for i, label_idx in enumerate(labels):
     
            if label_idx.item() == -100:

                if current_entity is not None:
                    entities.append((current_type, current_start, i-1))
                    current_entity = None
                    current_type = None
                    current_start = None
                continue
                
            label = self.idx_to_label.get(label_idx.item(), 'O')
            
            if label.startswith('B-'):
              
                if current_entity is not None:
                    entities.append((current_type, current_start, i-1))
                
                current_entity = label[2:]
                current_type = label[2:]
                current_start = i
                
            elif label.startswith('I-'):
           
                if current_entity == label[2:]:
                 
                    continue
                else:
                   
                    if current_entity is not None:
                        entities.append((current_type, current_start, i-1))
                    current_entity = label[2:]
                    current_type = label[2:]
                    current_start = i
                    
            else:  
              
                if current_entity is not None:
                    entities.append((current_type, current_start, i-1))
                    current_entity = None
                    current_type = None
                    current_start = None


        if current_entity is not None:
            entities.append((current_type, current_start, len(labels)-1))
            
        return entities

    def calculate_metrics(self, all_preds, all_labels, all_attention_masks):

        all_true_entities = []
        all_pred_entities = []
        all_correct_entities = []
        
        for preds, labels, attention_masks in zip(all_preds, all_labels, all_attention_masks):
            batch_size = labels.shape[0]
            
            for i in range(batch_size):
 
                seq_len = attention_masks[i].sum().item()
                
      
                true_labels = labels[i][:seq_len]
                pred_labels = preds[i][:seq_len]
                
           
                true_entities = self.extract_entities(true_labels)
                pred_entities = self.extract_entities(pred_labels)
                
                true_entity_set = set(true_entities)
                pred_entity_set = set(pred_entities)
                
                all_true_entities.extend(true_entities)
                all_pred_entities.extend(pred_entities)
                all_correct_entities.extend(true_entity_set & pred_entity_set)


        total_true = len(all_true_entities)
        total_pred = len(all_pred_entities)
        total_correct = len(all_correct_entities)
        

        category_metrics = {}
        for entity_type in ['PER', 'LOC', 'ORG']:
            true_type = [e for e in all_true_entities if e[0] == entity_type]
            pred_type = [e for e in all_pred_entities if e[0] == entity_type]
            correct_type = [e for e in all_correct_entities if e[0] == entity_type]
            
            precision = len(correct_type) / len(pred_type) if len(pred_type) > 0 else 0
            recall = len(correct_type) / len(true_type) if len(true_type) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            category_metrics[entity_type] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': len(true_type)
            }
        
        overall_metrics = {
            'category': category_metrics,
            'counts': {
                'true_entities': total_true,
                'pred_entities': total_pred,
                'correct_entities': total_correct
            }
        }
        
        return overall_metrics
    
    def show_metrics(self, all_preds, all_labels, all_attention_masks):

        entity_metrics = self.calculate_metrics(all_preds, all_labels, all_attention_masks)

        print("\n=== Category-wise Metrics ===")
        for category, metrics in entity_metrics['category'].items():
            print(f"{category}: Precision={metrics['precision']:.4f}, "
                f"Recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}, "
                f"Support={metrics['support']}")
                
        print(f"\nTotal Entities: True={entity_metrics['counts']['true_entities']}, "
            f"Pred={entity_metrics['counts']['pred_entities']}, "
            f"Correct={entity_metrics['counts']['correct_entities']}")
        

        total_precision = entity_metrics['counts']['correct_entities'] / entity_metrics['counts']['pred_entities'] if entity_metrics['counts']['pred_entities'] > 0 else 0
        total_recall = entity_metrics['counts']['correct_entities'] / entity_metrics['counts']['true_entities'] if entity_metrics['counts']['true_entities'] > 0 else 0
        total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0
        
        print(f"\nOverall: Precision={total_precision:.4f}, Recall={total_recall:.4f}, F1={total_f1:.4f}")