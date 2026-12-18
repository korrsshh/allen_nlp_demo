from typing import Dict, Iterable, Optional
import torch

from allennlp.data import DatasetReader, Instance, Vocabulary
from allennlp.data.data_loaders import SimpleDataLoader
from allennlp.data.fields import LabelField, TextField
from allennlp.data.token_indexers import SingleIdTokenIndexer
from allennlp.data.tokenizers import WhitespaceTokenizer
from allennlp.models import Model
from allennlp.modules.seq2vec_encoders import BagOfEmbeddingsEncoder
from allennlp.modules.text_field_embedders import BasicTextFieldEmbedder
from allennlp.modules.token_embedders import Embedding
from allennlp.nn import util
from allennlp.training.metrics import CategoricalAccuracy
from allennlp.training.gradient_descent_trainer import GradientDescentTrainer


# 1. Чтение и токенизация данных
class SentimentReader(DatasetReader):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tokenizer = WhitespaceTokenizer()
        self.token_indexers = {"tokens": SingleIdTokenIndexer(lowercase_tokens=True)}

    def _read(self, file_path: str) -> Iterable[Instance]:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                text, label = line.split("\t")
                yield self.text_to_instance(text, label)

    def text_to_instance(self, text: str, label: Optional[str] = None) -> Instance:
        tokens = self.tokenizer.tokenize(text)
        fields = {"text": TextField(tokens, self.token_indexers)}
        if label is not None:
            fields["label"] = LabelField(label)
        return Instance(fields)


# 2. Модель классификации на базе PyTorch + AllenNLP
class SimpleClassifier(Model):
    def __init__(self, vocab: Vocabulary, embed_dim: int = 16):
        super().__init__(vocab)
        token_embedding = Embedding(
            embedding_dim=embed_dim,
            num_embeddings=vocab.get_vocab_size("tokens"),
        )
        self.embedder = BasicTextFieldEmbedder({"tokens": token_embedding})
        self.encoder = BagOfEmbeddingsEncoder(embedding_dim=embed_dim, averaged=True)
        num_labels = vocab.get_vocab_size("labels")
        self.classifier = torch.nn.Linear(self.encoder.get_output_dim(), num_labels)
        self.accuracy = CategoricalAccuracy()

    def forward(
        self,
        text: Dict[str, Dict[str, torch.Tensor]],
        label: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        embedded = self.embedder(text)
        mask = util.get_text_field_mask(text)
        encoded = self.encoder(embedded, mask)
        logits = self.classifier(encoded)
        probs = torch.softmax(logits, dim=-1)

        output = {"logits": logits, "probs": probs}
        if label is not None:
            self.accuracy(logits, label)
            output["loss"] = torch.nn.functional.cross_entropy(logits, label)
        return output

    def get_metrics(self, reset: bool = False) -> Dict[str, float]:
        return {"accuracy": self.accuracy.get_metric(reset)}


def main():
    # Читаем датасет и строим словарь
    reader = SentimentReader()
    instances = list(reader.read("data.tsv"))
    vocab = Vocabulary.from_instances(instances)

    # Готовим DataLoader и привязываем словарь
    train_loader = SimpleDataLoader(instances, batch_size=2, shuffle=True)
    train_loader.index_with(vocab)

    # Инициализируем модель и цикл обучения
    model = SimpleClassifier(vocab, embed_dim=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    trainer = GradientDescentTrainer(
        model=model,
        optimizer=optimizer,
        data_loader=train_loader,
        num_epochs=25,
        cuda_device=-1,  # -1 означает обучение на CPU
    )
    trainer.train()

    # Инференс на новых фразах
    model.eval()
    test_phrases = [
        "очень классный сюжет и отличная музыка",
        "скучный сценарий, вообще не понравилось",
    ]
    print("\n--- Предсказания ---")
    for phrase in test_phrases:
        instance = reader.text_to_instance(phrase)
        result = model.forward_on_instance(instance)
        probs = result["probs"]
        best_idx = int(probs.argmax())
        predicted_label = vocab.get_token_from_index(best_idx, namespace="labels")
        print(f"Текст: «{phrase}» -> {predicted_label} ({probs[best_idx]:.2%})")


if __name__ == "__main__":
    main()