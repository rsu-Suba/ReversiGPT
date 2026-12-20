import { OthelloBoard } from "./OthelloBoard.mjs";

class MCTSNode {
    constructor(gameBoard, player, parent = null, move = null, prior = 0.0) {
        this.gameBoard = gameBoard;
        this.player = player;
        this.parent = parent;
        this.move = move;
        this.prior = prior;
        this.children = {};
        this.visits = 0;
        this.valueSum = 0.0;
        this.isGameOver = gameBoard.isGameOver();
        this.winner = this.isGameOver ? gameBoard.getWinner() : null;
    }

    get qValue() {
        return this.visits === 0 ? 0 : this.valueSum / this.visits;
    }

    ucbScore(cPuct) {
        if (!this.parent) return 0;
        const u = cPuct * this.prior * Math.sqrt(this.parent.visits) / (1 + this.visits);
        return -this.qValue + u;
    }

    selectChild(cPuct) {
        let bestChild = null;
        let bestScore = -Infinity;

        for (const move in this.children) {
            const child = this.children[move];
            const score = child.ucbScore(cPuct);
            if (score > bestScore) {
                bestScore = score;
                bestChild = child;
            }
        }
        return bestChild;
    }

    update(value) {
        this.visits++;
        this.valueSum += value;
    }
}

export class MCTS {
    constructor(model, cPuct = 2.0) {
        this.model = model;
        this.cPuct = cPuct;
    }

    async search(rootBoard, sims = 50, onProgress = null) {
        const rootPlayer = rootBoard.currentPlayer;
        const root = new MCTSNode(rootBoard.clone(), rootPlayer);

        await this.expand(root);
        for (let i = 0; i < sims; i++) {
            let node = root;
            const path = [node];
            while (Object.keys(node.children).length > 0 && !node.isGameOver) {
                node = node.selectChild(this.cPuct);
                path.push(node);
            }

            let value = 0;
            if (!node.isGameOver) {
                value = await this.expand(node);
            } else {
                if (node.winner === 0) value = 0;
                else value = (node.winner === node.player) ? 1 : -1;
            }

            for (let j = path.length - 1; j >= 0; j--) {
                const pathNode = path[j];
                const v = (pathNode.player === node.player) ? value : -value;
                pathNode.update(v);
            }
            
            if (onProgress) {
                onProgress(root);
            }
            // Yield to browser less frequently for heavy models
            if (i % 10 === 0) await new Promise(r => setTimeout(r, 0));
        }

        return root;
    }

    async expand(node) {
        const board = node.gameBoard;
        let numPlanes = 2;
        if (this.model.inputs[0] && this.model.inputs[0].shape && this.model.inputs[0].shape[3] === 3) {
            numPlanes = 3;
        }
        const mainInput = tf.tensor4d([board.boardToInputPlanes(numPlanes)], [1, 8, 8, numPlanes], "float32");
        
        let predictions;
        let dummy1, dummy2;

        // Optimized execution branching
        if (this.model.inputs.length > 1) {
            // TD-4 Support: Multiple inputs likely imply dynamic control flow (TeacherForcingSwitch)
            dummy1 = tf.zerosLike(mainInput);
            dummy2 = tf.zerosLike(mainInput);
            const inputs = [mainInput, dummy1, dummy2];
            
            if (this.model.executeAsync) {
                predictions = await this.model.executeAsync(inputs);
            } else {
                predictions = this.model.predict(inputs);
            }
        } else {
            // Standard models (MoE-1, etc.): Synchronous predict is faster and warning-free
            predictions = this.model.predict(mainInput);
        }
        
        let pTensor, vTensor, rec5Tensor, rec10Tensor;

        // Robust extraction logic
        let outputList = [];
        if (Array.isArray(predictions)) {
            outputList = predictions;
        } else if (predictions instanceof tf.Tensor) {
            outputList = [predictions];
        } else {
            // Object / Map - Try names first
            if (predictions['p']) pTensor = predictions['p'];
            if (predictions['v']) vTensor = predictions['v'];
            if (predictions['rec5']) rec5Tensor = predictions['rec5'];
            if (predictions['rec10']) rec10Tensor = predictions['rec10'];
            
            if (!pTensor || !vTensor) {
                 outputList = Object.values(predictions);
            }
        }

        if (outputList.length > 0) {
            const recs = [];
            for (const t of outputList) {
                if (t.size === 64) pTensor = t;
                else if (t.size === 1 || t.size === 2) vTensor = t;
                else if (t.size === 128) recs.push(t);
            }
            if (recs.length >= 1) rec5Tensor = recs[0];
            if (recs.length >= 2) rec10Tensor = recs[1];
        }
        
        if (!pTensor || !vTensor) {
            console.error("Critical: Could not identify Policy or Value tensors from model output.", predictions);
            mainInput.dispose();
            if (dummy1) dummy1.dispose();
            if (dummy2) dummy2.dispose();
            // Dispose any found tensors to avoid leak
            if (pTensor) pTensor.dispose();
            if (vTensor) vTensor.dispose();
            if (rec5Tensor) rec5Tensor.dispose();
            if (rec10Tensor) rec10Tensor.dispose();
            if (Array.isArray(outputList)) outputList.forEach(t => t !== pTensor && t !== vTensor && t !== rec5Tensor && t !== rec10Tensor ? t.dispose() : null);
            return 0; // Fallback
        }

        const policy = await pTensor.data();
        const value = (await vTensor.data())[0];
        
        if (rec5Tensor && rec10Tensor) {
            const r5 = await rec5Tensor.data();
            const r10 = await rec10Tensor.data();
            window.lastFutureRecon = { rec5: r5, rec10: r10 };
        } else if (rec5Tensor) {
             const r5 = await rec5Tensor.data();
             window.lastFutureRecon = { rec5: r5, rec10: new Float32Array(128) };
        }

        // Cleanup
        mainInput.dispose();
        if (dummy1) dummy1.dispose();
        if (dummy2) dummy2.dispose();
        
        pTensor.dispose();
        vTensor.dispose();
        if (rec5Tensor) rec5Tensor.dispose();
        if (rec10Tensor) rec10Tensor.dispose();
        // Also dispose any other unused tensors in the list
        if (outputList.length > 0) {
             outputList.forEach(t => {
                 if(t !== pTensor && t !== vTensor && t !== rec5Tensor && t !== rec10Tensor) t.dispose();
             });
        }

        const legalMoves = board.getLegalMoves();
        
        let policySum = 0;
        const validProbs = {};
        
        if (legalMoves.length > 0) {
            for (const move of legalMoves) {
                const p = policy[move];
                validProbs[move] = p;
                policySum += p;
            }
            
            for (const move of legalMoves) {
                const prob = policySum > 0 ? validProbs[move] / policySum : 1.0 / legalMoves.length;
                
                const nextBoard = board.clone();
                nextBoard.applyMove(move);
                
                const child = new MCTSNode(nextBoard, nextBoard.currentPlayer, node, move, prob);
                node.children[move] = child;
            }
        } else {
            const nextBoard = board.clone();
            nextBoard.applyMove(-1);
            const child = new MCTSNode(nextBoard, nextBoard.currentPlayer, node, -1, 1.0);
            node.children[-1] = child;
        }

        return value;
    }
}
