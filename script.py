import asyncio
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import logging
import sys
import argparse
import uuid
import random
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).parent / "src"))

# ============================================================
# 1. CIFAR-10 Model Definition
# ============================================================

class CIFAR10CNN(nn.Module):
    """CNN model for CIFAR-10."""
    
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


# ============================================================
# 2. Random Peer Selection Function
# ============================================================

def select_random_peers(all_peers: list, max_peers: int, node_id: str) -> list:
    """
    Tüm peer'lardan rastgele max_peers kadar seç.
    
    Args:
        all_peers: Tüm bilinen peer ID'leri
        max_peers: Maksimum peer sayısı
        node_id: Kendi node ID'miz (seed için)
    
    Returns:
        Rastgele seçilmiş peer listesi
    """
    if len(all_peers) <= max_peers:
        return all_peers
    
    # Her round için farklı rastgelelik sağlamak için time-based seed
    seed = hash(f"{node_id}-{time.time():.0f}") % (2**32)
    rng = random.Random(seed)
    
    selected = rng.sample(all_peers, max_peers)
    return selected


# ============================================================
# 3. Peer Rediscovery Function
# ============================================================

async def rediscover_peers(node, log_print, min_peers=1, timeout=30):
    """Peer'ları yeniden keşfet."""
    log_print("   🔄 Peer rediscovery başlatılıyor...")

    if hasattr(node.community, '_send_discovery_announce'):
        for _ in range(3):
            await node.community._send_discovery_announce()
            await asyncio.sleep(1)

    start_time = time.time()
    while time.time() - start_time < timeout:
        peers = node.gl_node.aggregator.known_peers
        if len(peers) >= min_peers:
            peer_list = list(peers.keys())
            log_print(f"   ✅ {len(peer_list)} peer bulundu: {peer_list}")
            return peer_list

        if int(time.time()) % 5 == 0:
            if hasattr(node.community, '_send_discovery_announce'):
                await node.community._send_discovery_announce()

        await asyncio.sleep(1)

    peers = list(node.gl_node.aggregator.known_peers.keys())
    if peers:
        log_print(f"   ⚠️ Timeout, mevcut peer'lar: {peers}")
    else:
        log_print("   ❌ Hiç peer bulunamadı!")
    return peers


# ============================================================
# 4. Main Function
# ============================================================

async def main():
    parser = argparse.ArgumentParser(description="QuinkGL with Random Peer Selection")
    parser.add_argument("--node-id", type=str, default=None, help="Unique ID for this node")
    parser.add_argument("--data-offset", type=int, default=0, help="Start index for data slice")
    parser.add_argument("--data-limit", type=int, default=5000, help="Number of samples to use")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=1, help="Local epochs per round")
    parser.add_argument("--rounds", type=int, default=5, help="Number of gossip rounds")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--max-peers", type=int, default=2, help="Max peers to send model to per round")
    parser.add_argument("--port", type=int, default=7000, help="UDP port for P2P communication")
    parser.add_argument("--rediscover-timeout", type=int, default=30, help="Peer rediscovery timeout")
    
    args = parser.parse_args()
    
    node_id = args.node_id if args.node_id else f"node-{uuid.uuid4().hex[:6]}"
    max_peers = args.max_peers
    
    # Setup logging
    log_filename = f'client_{node_id}.log'
    logging.basicConfig(
        filename=log_filename,
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        datefmt='%H:%M:%S'
    )

    def log_print(*print_args, **kwargs):
        print(*print_args, **kwargs)
        message = " ".join(map(str, print_args))
        logging.info(message)
    
    log_print(f"📝 Logging to {log_filename}")
    log_print(f"🎲 Max peers per round: {max_peers}")

    try:
        from quinkgl import (
            GossipNode,
            PyTorchModel,
            RandomTopology,
            FedAvg,
            TrainingConfig
        )
    except ImportError:
        log_print("⚠️  Could not import quinkgl.")
        return

    log_print(f"✅ Model defined: CIFAR10CNN")
    
    # Data Loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    log_print("📥 Downloading CIFAR-10...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    
    end_index = min(len(trainset), args.data_offset + args.data_limit)
    indices = list(range(args.data_offset, end_index))
    subset_data = torch.utils.data.Subset(trainset, indices)
    train_loader = torch.utils.data.DataLoader(
        subset_data, batch_size=args.batch_size, shuffle=True, num_workers=2
    )
    log_print(f"✅ Client {node_id} data loaded: {len(indices)} samples")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log_print(f"🖥️ Device: {device}")
    
    pytorch_model = CIFAR10CNN().to(device)
    model = PyTorchModel(pytorch_model, device=device)
    
    node = GossipNode(
        node_id=node_id,
        domain="cifar10-gossip-local",
        model=model,
        port=args.port,
        topology=RandomTopology(seed=42),
        aggregation=FedAvg(weight_by="data_size"),
        gossip_interval=30.0,
        training_config=TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr
        )
    )
    log_print(f"✅ GossipNode created: {node_id}")
    
    received_models_count = 0
    max_rounds = args.rounds
    
    log_print("=" * 60)
    log_print(f"  🚀 QuinkGL Gossip Learning (Random Peers) - {node_id}")
    log_print(f"  🎲 Max {max_peers} peers per round")
    log_print("=" * 60)
    
    log_print("\n[1/3] Starting Node...")
    await node.start()
    log_print("      ✅ Node started!")
    
    # Callback
    original_callback = node.community.on_model_update_callback
    
    async def on_model_update_with_logging(sender_id, weights, sample_count, round_number, loss, accuracy):
        nonlocal received_models_count
        received_models_count += 1
        log_print(f"   📥 Model received: {sender_id} (round={round_number}, acc={accuracy:.2f}%)")
        if original_callback:
            await original_callback(sender_id, weights, sample_count, round_number, loss, accuracy)
    
    node.community.on_model_update_callback = on_model_update_with_logging
    
    # Initial Peer Discovery
    log_print("\n[2/3] Waiting for peers...")
    for attempt in range(120):
        peers = node.gl_node.aggregator.known_peers
        if len(peers) > 0:
            log_print(f"      ✅ Peer(s) found: {list(peers.keys())}")
            await asyncio.sleep(5)
            break
        await asyncio.sleep(1)
        if attempt % 15 == 0 and attempt > 0:
            log_print(f"      ... {attempt}s passed...")
    
    log_print("\n      ⏳ Waiting 10s for synchronization...")
    await asyncio.sleep(10)
    
    log_print(f"\n[3/3] Starting Gossip Learning ({max_rounds} rounds)...")
    log_print("-" * 60)
    
    for round_num in range(1, max_rounds + 1):
        round_start = time.time()
        
        log_print(f"\n📍 Round {round_num}/{max_rounds}")
        log_print("-" * 40)
        
        # Peer Rediscovery
        if round_num > 1:
            await rediscover_peers(node, log_print, min_peers=1, timeout=args.rediscover_timeout)
        
        # Aggregation
        if round_num > 1:
            log_print(f"   ⏳ Waiting for peer models...")
            wait_start = time.time()

            while time.time() - wait_start < 90:
                pending = node.gl_node.aggregator.pending_updates
                if pending:
                    log_print(f"   🔄 Aggregating ({len(pending)} models)...")
                    await node.gl_node.aggregator._aggregate_models()
                    new_weights = node.gl_node.model.get_weights()
                    pytorch_model.load_state_dict({
                        k: torch.tensor(v).to(device) for k, v in new_weights.items()
                    })
                    log_print("   ✅ Aggregation complete!")
                    break
                await asyncio.sleep(1)
                if int(time.time()) % 5 == 0:
                    if hasattr(node.community, '_send_discovery_announce'):
                        await node.community._send_discovery_announce()
            else:
                log_print("   ⚠️ Timeout: No models received.")
        
        # Local Training
        log_print("   🔄 Training locally...")
        total_loss, total_correct, total_samples = 0, 0, 0
        
        pytorch_model.train()
        optimizer = torch.optim.Adam(pytorch_model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            if batch_idx >= 50:
                break
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = pytorch_model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_correct += output.argmax(1).eq(target).sum().item()
            total_samples += len(target)
            
            if batch_idx % 10 == 0:
                await asyncio.sleep(0)
        
        avg_loss = total_loss / max(1, min(50, len(train_loader))) if total_samples > 0 else 0
        accuracy = 100.0 * total_correct / total_samples if total_samples > 0 else 0
        log_print(f"   📊 Training done: Loss={avg_loss:.4f}, Accuracy={accuracy:.2f}%")
        
        model.set_weights(model.get_weights())
        
        # ========== RANDOM PEER SELECTION ==========
        all_peers = list(node.gl_node.aggregator.known_peers.keys())
        
        if all_peers:
            # Rastgele max_peers kadar seç
            selected_peers = select_random_peers(all_peers, max_peers, node_id)
            
            log_print(f"   🎲 Tüm peer'lar: {all_peers}")
            log_print(f"   🎯 Seçilen peer'lar ({len(selected_peers)}/{len(all_peers)}): {selected_peers}")
            
            for peer_id in selected_peers:
                try:
                    await node.community.send_model_update(
                        target_node_id=peer_id,
                        weights=model.get_weights(),
                        sample_count=total_samples,
                        round_number=round_num,
                        loss=avg_loss,
                        accuracy=accuracy
                    )
                    log_print(f"   📤 ✓ Sent → {peer_id}")
                except Exception as e:
                    log_print(f"   ⚠️ Send error to {peer_id}: {e}")
        else:
            log_print("   ⚠️ No peers available.")
            await rediscover_peers(node, log_print, min_peers=1, timeout=15)
        
        log_print(f"\n   ⏱️ Round {round_num} finished in ({time.time() - round_start:.1f}s)")
    
    log_print("\n" + "=" * 60)
    log_print("  ✅ Gossip Learning Completed!")
    log_print("=" * 60)
    log_print(f"\n📊 Summary: {max_rounds} rounds, {received_models_count} models received")
    
    # Test
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False)
    
    pytorch_model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            correct += pytorch_model(data).argmax(1).eq(target).sum().item()
            total += len(target)
    
    log_print(f"\n🎯 Final Test Accuracy: {100.0 * correct / total:.2f}%")


if __name__ == "__main__":
    asyncio.run(main())