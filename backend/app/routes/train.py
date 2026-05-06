"""
Training Route — /api/train-model

Trains the E-GraphSAGE model on a selected dataset with support for
sampling strategies, imbalance-aware losses, and threshold tuning.
"""

import torch
from fastapi import APIRouter, Request
from pydantic import BaseModel
from typing import List, Optional

from app.config import DATASETS, MODEL_CONFIG, MODEL_DIR, SAMPLING_CONFIG
from app.models.egraphsage import EGraphSAGE
from app.models.training_utils import train_egraphsage, compare_sampling_runtime
from app.preprocessing.dataset_loader import load_dataset
from app.preprocessing.graph_builder import build_graph_from_flows, create_train_test_split
from app.training.benchmark import PAPER_TARGETS, run_paper_benchmark
from app.utils.metrics import compute_metrics, compute_class_weights

router = APIRouter()


class TrainRequest(BaseModel):
    dataset: str = "nf-bot-iot"
    classification: str = "binary"                       
    epochs: int = 50
    max_samples: int = 50000
    learning_rate: float = 0.001
    hidden_dim: int = 128
    sampling_mode: str = "none"                                
    neighbors_per_hop: int = 12
    hops: int = 2
    seed_edges_per_batch: int = 2048
    min_seeds_per_missing_class: int = 8
    preserve_top_k: int = 2
    loss_name: str = "cross_entropy"                         
    focal_gamma: float = 2.0
    threshold_tuning: bool = True
    threshold_objective: str = "f1"               
    num_layers: int = MODEL_CONFIG.get("K", 2)
    use_batchnorm: bool = True
    dropout: float = MODEL_CONFIG["dropout"]
    runtime_compare: bool = True
    runtime_compare_epochs: int = 3
    eval_datasets: Optional[List[str]] = None


class PaperBenchmarkRequest(BaseModel):
    datasets: List[str] = ["nf-bot-iot", "nf-ton-iot", "bot-iot", "ton-iot"]
    classification: str = "binary"
    epochs: int = 3
    max_samples: int = 12000
    learning_rate: float = 0.001
    hidden_dim: int = 128
    sampling_mode: str = "non_uniform"
    neighbors_per_hop: int = 12
    hops: int = 2
    seed_edges_per_batch: int = 1024
    min_seeds_per_missing_class: int = 8
    preserve_top_k: int = 2
    loss_name: str = "focal"
    focal_gamma: float = 2.0
    threshold_tuning: bool = True
    threshold_objective: str = "f1"
    num_layers: int = 3
    use_batchnorm: bool = True
    dropout: float = MODEL_CONFIG["dropout"]
    runtime_compare: bool = True
    runtime_compare_epochs: int = 1


@router.post("/train-model")
async def train_model(req: TrainRequest, request: Request):
    """Train the E-GraphSAGE model on selected dataset."""
    
    app = request.app
    dataset_name = req.dataset
    
                            
    app.state.training_status[dataset_name] = {
        "status": "loading",
        "progress": 0,
        "message": "Loading dataset..."
    }
    
    try:
                      
        df, columns = load_dataset(dataset_name, max_samples=req.max_samples)
        
        app.state.training_status[dataset_name]["message"] = "Building graph..."
        app.state.training_status[dataset_name]["progress"] = 10
        
                                                             
        label_col = columns["label"]
        attack_type_col = columns.get("attack_type")
        
        if req.classification == "multi" and attack_type_col:
            label_col = attack_type_col
        
                     
        data, metadata = build_graph_from_flows(
            df,
            src_ip_col=columns["src_ip"],
            src_port_col=columns["src_port"],
            dst_ip_col=columns["dst_ip"],
            dst_port_col=columns["dst_port"],
            label_col=label_col,
            attack_type_col=attack_type_col if req.classification == "binary" else attack_type_col,
            max_flows=req.max_samples,
            randomize_src_ip=False,
            binary_labels=req.classification == "binary",
        )
        
                          
        data = create_train_test_split(data, test_ratio=0.2)
        
                                                                                          
        unique_classes = len(torch.unique(data.y))
        num_classes = max(2, unique_classes) if req.classification == "binary" else unique_classes
        
                                           
        class_weights = compute_class_weights(data.y[data.train_mask].numpy())
        weight_tensor = torch.ones(num_classes)
        for cls, w in class_weights.items():
            if cls < num_classes:
                weight_tensor[cls] = w
        
        app.state.training_status[dataset_name]["message"] = "Initializing model..."
        app.state.training_status[dataset_name]["progress"] = 20

        sampling_mode = (req.sampling_mode or SAMPLING_CONFIG["mode"]).lower()
        loss_name = (req.loss_name or "cross_entropy").lower()
        threshold_objective = (req.threshold_objective or "f1").lower()

        if sampling_mode not in {"none", "uniform", "non_uniform"}:
            raise ValueError("sampling_mode must be one of: none, uniform, non_uniform")
        if loss_name not in {"cross_entropy", "focal"}:
            raise ValueError("loss_name must be one of: cross_entropy, focal")
        if threshold_objective not in {"f1", "recall"}:
            raise ValueError("threshold_objective must be one of: f1, recall")
        if req.num_layers < 2:
            raise ValueError("num_layers must be at least 2")

        if req.classification == "binary":
            label_names = ["Benign", "Attack"]
        else:
            label_names = metadata.get("label_names") or metadata.get("attack_type_names")
        
                                               
        model = EGraphSAGE(
            node_feat_dim=data.x.size(1),
            edge_feat_dim=data.edge_attr.size(1),
            hidden_dim=req.hidden_dim,
            num_classes=num_classes,
            dropout=req.dropout,
            num_layers=req.num_layers,
            use_batchnorm=req.use_batchnorm,
        )

                                                                      
        app.state.training_status[dataset_name]["status"] = "training"
        training_output = train_egraphsage(
            model=model,
            data=data,
            epochs=req.epochs,
            learning_rate=req.learning_rate,
            class_weights=weight_tensor,
            sampling_mode=sampling_mode,
            neighbors_per_hop=req.neighbors_per_hop,
            hops=req.hops,
            seed_edges_per_batch=req.seed_edges_per_batch,
            loss_name=loss_name,
            focal_gamma=req.focal_gamma,
            threshold_tuning=req.threshold_tuning,
            threshold_objective=threshold_objective,
            min_seeds_per_missing_class=req.min_seeds_per_missing_class,
            preserve_top_k=req.preserve_top_k,
            label_names=label_names,
        )

        training_history = training_output["history"]
        runtime_stats = training_output["runtime"]
        final_eval = training_output.get("evaluation", {})
        final_metrics = final_eval.get("metrics", {})
        best_threshold = float(final_eval.get("best_threshold", 0.5))

                                                                                 
        eval_results = {}
        eval_targets = req.eval_datasets or ["ton-iot", "bot-iot"]
        train_feature_cols = metadata.get("feature_names", [])
        train_scaler = metadata.get("scaler")

        for eval_dataset in eval_targets:
            if eval_dataset == dataset_name:
                continue
            try:
                eval_df, eval_cols = load_dataset(eval_dataset, max_samples=max(1000, req.max_samples // 2))
                eval_graph, eval_meta = build_graph_from_flows(
                    eval_df,
                    src_ip_col=eval_cols["src_ip"],
                    src_port_col=eval_cols["src_port"],
                    dst_ip_col=eval_cols["dst_ip"],
                    dst_port_col=eval_cols["dst_port"],
                    label_col=eval_cols["label"],
                    attack_type_col=eval_cols.get("attack_type"),
                    feature_cols=train_feature_cols,
                    scaler=train_scaler,
                    fit_scaler=False,
                    randomize_src_ip=False,
                    binary_labels=True,
                )

                with torch.no_grad():
                    eval_logits = model(eval_graph)
                    if req.classification == "binary" and eval_logits.size(1) == 2:
                        eval_probs = torch.softmax(eval_logits, dim=-1)[:, 1].numpy()
                        eval_preds = (eval_probs >= best_threshold).astype(int)
                    else:
                        eval_preds = eval_logits.argmax(dim=-1).numpy()
                    eval_true = eval_graph.y.numpy()

                eval_results[eval_dataset] = {
                    "num_edges": int(eval_graph.edge_index.size(1)),
                    "num_nodes": int(eval_graph.x.size(0)),
                    "threshold": best_threshold if req.classification == "binary" else None,
                    "metrics": compute_metrics(eval_true, eval_preds, label_names=["Benign", "Attack"]),
                }
            except Exception as eval_err:
                eval_results[eval_dataset] = {
                    "error": str(eval_err),
                }

        runtime_comparison = None
        if req.runtime_compare:
            compare_epochs = max(1, req.runtime_compare_epochs or SAMPLING_CONFIG["runtime_compare_epochs"])

            def _factory():
                return EGraphSAGE(
                    node_feat_dim=data.x.size(1),
                    edge_feat_dim=data.edge_attr.size(1),
                    hidden_dim=req.hidden_dim,
                    num_classes=num_classes,
                    dropout=req.dropout,
                    num_layers=req.num_layers,
                    use_batchnorm=req.use_batchnorm,
                )

            runtime_comparison = compare_sampling_runtime(
                model_factory=_factory,
                data=data,
                epochs=compare_epochs,
                learning_rate=req.learning_rate,
                class_weights=weight_tensor,
                neighbors_per_hop=req.neighbors_per_hop,
                hops=req.hops,
                seed_edges_per_batch=req.seed_edges_per_batch,
                loss_name=loss_name,
                focal_gamma=req.focal_gamma,
                threshold_tuning=req.threshold_tuning,
                threshold_objective=threshold_objective,
                min_seeds_per_missing_class=req.min_seeds_per_missing_class,
                preserve_top_k=req.preserve_top_k,
                label_names=label_names,
            )
        
                    
        model_path = MODEL_DIR / f"egraphsage_{dataset_name}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {
                "node_feat_dim": data.x.size(1),
                "edge_feat_dim": data.edge_attr.size(1),
                "hidden_dim": req.hidden_dim,
                "num_classes": num_classes,
                "num_layers": req.num_layers,
                "use_batchnorm": req.use_batchnorm,
                "dropout": req.dropout,
                "loss_name": loss_name,
                "focal_gamma": req.focal_gamma,
                "threshold_tuning": req.threshold_tuning,
                "threshold_objective": threshold_objective,
            },
            "metrics": final_metrics,
            "metadata": {k: v for k, v in metadata.items() if k != "scaler"},
            "runtime": runtime_stats,
            "runtime_comparison": runtime_comparison,
            "cross_dataset_metrics": eval_results,
            "best_threshold": best_threshold,
            "class_distribution": training_output.get("class_distribution", {}),
        }, model_path)
        
                            
        app.state.models[dataset_name] = model
        app.state.graphs[dataset_name] = data
        app.state.metadata[dataset_name] = metadata
        app.state.metrics[dataset_name] = final_metrics
        app.state.metadata[dataset_name]["runtime"] = runtime_stats
        app.state.metadata[dataset_name]["runtime_comparison"] = runtime_comparison
        app.state.metadata[dataset_name]["cross_dataset_metrics"] = eval_results
        app.state.metadata[dataset_name]["best_threshold"] = best_threshold
        app.state.metadata[dataset_name]["class_distribution"] = training_output.get("class_distribution", {})
        
        app.state.training_status[dataset_name] = {
            "status": "completed",
            "progress": 100,
            "message": "Training complete!",
            "history": training_history,
            "runtime": runtime_stats,
        }
        
        return {
            "status": "completed",
            "dataset": dataset_name,
            "epochs": req.epochs,
            "sampling_mode": sampling_mode,
            "loss_name": loss_name,
            "threshold_objective": threshold_objective,
            "best_threshold": best_threshold,
            "metrics": final_metrics,
            "training_history": training_history,
            "runtime": runtime_stats,
            "runtime_comparison": runtime_comparison,
            "cross_dataset_metrics": eval_results,
            "class_distribution": training_output.get("class_distribution", {}),
            "graph_info": {
                "num_nodes": metadata["num_nodes"],
                "num_edges": metadata["num_edges"],
                "num_features": metadata["num_features"],
            }
        }
        
    except Exception as e:
        app.state.training_status[dataset_name] = {
            "status": "error",
            "progress": 0,
            "message": str(e),
        }
        return {"status": "error", "message": str(e)}


@router.post("/benchmark-paper")
async def benchmark_paper(req: PaperBenchmarkRequest):
    """Run paper-style benchmark across selected datasets and return comparison artifacts."""
    unknown = [name for name in req.datasets if name not in DATASETS]
    if unknown:
        return {
            "status": "error",
            "message": f"Unknown datasets: {unknown}",
            "available_datasets": list(DATASETS.keys()),
        }

    benchmark = run_paper_benchmark(
        datasets=req.datasets,
        classification=req.classification,
        epochs=req.epochs,
        max_samples=req.max_samples,
        learning_rate=req.learning_rate,
        hidden_dim=req.hidden_dim,
        sampling_mode=req.sampling_mode,
        neighbors_per_hop=req.neighbors_per_hop,
        hops=req.hops,
        seed_edges_per_batch=req.seed_edges_per_batch,
        min_seeds_per_missing_class=req.min_seeds_per_missing_class,
        preserve_top_k=req.preserve_top_k,
        loss_name=req.loss_name,
        focal_gamma=req.focal_gamma,
        threshold_tuning=req.threshold_tuning,
        threshold_objective=req.threshold_objective,
        num_layers=req.num_layers,
        use_batchnorm=req.use_batchnorm,
        dropout=req.dropout,
        runtime_compare=req.runtime_compare,
        runtime_compare_epochs=req.runtime_compare_epochs,
    )

    return {
        "status": "completed",
        "paper_targets": PAPER_TARGETS,
        **benchmark,
    }


@router.get("/training-status/{dataset}")
async def get_training_status(dataset: str, request: Request):
    """Get current training status for a dataset."""
    status = request.app.state.training_status.get(dataset, {
        "status": "not_started",
        "progress": 0,
        "message": "Training has not been started"
    })
    return status


@router.get("/metrics/{dataset}")
async def get_metrics(dataset: str, request: Request):
    """Get evaluation metrics for a trained model."""
    metrics = request.app.state.metrics.get(dataset)
    if not metrics:
        return {"error": "No metrics available. Train the model first."}
    return metrics
