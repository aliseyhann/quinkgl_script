# How To Run

## 1. Sistem bagimliligi

```bash
brew install libsodium
```

## 2. Virtual environment olustur

Python 3.12 kullanmaniz onerilir.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

## 3. Requirements kur

```bash
pip install -r requirements.txt
```

## 4. Node'u calistir

```bash
python -u run_node.py --node-id node1 --port 7000 --data-offset 0 --data-limit 5000
```

## 5. Ikinci cihazda calistirma

Ikinci cihazda ayni adimlari uygulayin, ama farkli `node-id` ve farkli `port`
kullanin:

```bash
python -u run_node.py --node-id node2 --port 7001 --data-offset 5000 --data-limit 5000
```
