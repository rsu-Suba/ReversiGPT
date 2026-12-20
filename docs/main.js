import { OthelloBoard } from "./js/OthelloBoard.mjs";
import { MCTS } from "./js/MCTS.mjs";

const boardElement = document.getElementById("board");
const currentPlayerSpan = document.getElementById("current-player");
const blackScoreSpan = document.getElementById("black-score");
const whiteScoreSpan = document.getElementById("white-score");
const gameMessage = document.getElementById("game-message");
const tempMessage = document.getElementById("temp-message");
const resetButton = document.getElementById("reset-button");
const mainOverlay = document.getElementById("main-overlay");
const debugOverlay = document.getElementById("debug-overlay");
// Settings Elements
const settingsToggle = document.getElementById("settings-button");
const settingsPanel = document.getElementById("settings-panel");
const optBlack = document.getElementById("opt-black");
const optWhite = document.getElementById("opt-white");
const optHeatmap = document.getElementById("opt-heatmap");
const optLines = document.getElementById("opt-lines");
const optLegal = document.getElementById("opt-legal");

const resetBtn = document.getElementById("reset-button");
const reviewButton = document.getElementById("review-button");
const debugView = document.getElementById("debug-view");
const debugCloseBtn = document.getElementById("debug-close");
const debugStartBtn = document.getElementById("debug-start");
const debugPrevBtn = document.getElementById("debug-prev");
const debugNextBtn = document.getElementById("debug-next");
const debugEndBtn = document.getElementById("debug-end");

// Future Prediction Elements
const futureView = document.getElementById("future-view");


let isThinking = false;
let gameBoard;
const loadedModels = {};

let settings = {
    heatmap: true,
    lines: true,
    legalMoves: true,
    black: "human", // human, m2_1, moe1
    white: "m2_1"
};

const MCTS_SIMS = 20;
const MCTS_PUCT = 1.41;

async function initGame() {
    await tf.ready();
    loadSettings();
    initSettingsListeners();

    gameBoard = new OthelloBoard();
    
    // Preload required models
    await ensureModelsLoaded();

    console.log(`AI Configuration: Sims=${MCTS_SIMS}, PUCT=${MCTS_PUCT}`);

    renderBoard();
    updateGameInfo();

    reviewButton.style.display = "none";
    debugView.classList.add("hidden");

    // Initialize empty future boards


    checkNextMove();
}

async function ensureModelsLoaded() {
    const needed = new Set();
    if (settings.black !== 'human') needed.add(settings.black);
    if (settings.white !== 'human') needed.add(settings.white);

    for (const modelId of needed) {
        if (!loadedModels[modelId]) {
            await loadModel(modelId);
        }
    }
}

async function loadModel(modelId) {
    if (loadedModels[modelId]) return;

    let modelPath;
        if (modelId === "m2_1") {
            modelPath = "./tfjs/M2_1/model.json";
        } else {
            modelPath = "./tfjs_moe1/model.json";
        }

    console.log(`Loading AI model (${modelId}) from ${modelPath}...`);
    try {
        showTempMessage(`Loading ${modelId}...`);
        
        // We now use loadGraphModel for all models as it's the most robust
        const model = await tf.loadGraphModel(modelPath);
        loadedModels[modelId] = model;
        console.log(`AI model (${modelId}) loaded.`);
    } catch (e) {
        console.error(`Failed to load model ${modelId}:`, e);
        showTempMessage(`Failed to load ${modelId}!`);
    }
}

function isHumanTurn() {
    if (gameBoard.isGameOver()) return false;
    const playerType = gameBoard.currentPlayer === 1 ? settings.black : settings.white;
    return playerType === "human";
}

function checkNextMove() {
    if (gameBoard.isGameOver()) return;
    
    if (!isHumanTurn()) {
        // AI Turn
        if (!isThinking) {
            setTimeout(makeAIMove, 1); // Small delay for visual pacing
        }
    }
}

function renderBoard() {
    boardElement.innerHTML = "";
    const blackPieces = gameBoard.blackBoard;
    const whitePieces = gameBoard.whiteBoard;
    const legalMoves = gameBoard.getLegalMoves();
    const humanTurn = isHumanTurn();

    for (let i = 0; i < gameBoard.BOARD_SIZE; i++) {
        const cell = document.createElement("div");
        cell.classList.add("cell");
        cell.dataset.index = i;

        if ((blackPieces >> BigInt(i)) & 1n) {
            const piece = document.createElement("div");
            piece.classList.add("piece", "black");
            cell.appendChild(piece);
        } else if ((whitePieces >> BigInt(i)) & 1n) {
            const piece = document.createElement("div");
            piece.classList.add("piece", "white");
            cell.appendChild(piece);
        }

        if (legalMoves.includes(i)) {
            if (humanTurn) {
                if (settings.legalMoves) {
                    cell.classList.add("valid-move");
                }
                cell.addEventListener("click", () => handleMove(i));
            }
        }

        boardElement.appendChild(cell);
    }
}

function updateGameInfo() {
    const currentPlayerName = gameBoard.currentPlayer === 1 ? "Black" : "White";
    const p1Type = settings.black === "human" ? "Human" : settings.black.toUpperCase();
    const p2Type = settings.white === "human" ? "Human" : settings.white.toUpperCase();
    const currentType = gameBoard.currentPlayer === 1 ? p1Type : p2Type;

    currentPlayerSpan.textContent = `${currentType} (${currentPlayerName})`;
    blackScoreSpan.textContent = gameBoard.countSetBits(gameBoard.blackBoard);
    whiteScoreSpan.textContent = gameBoard.countSetBits(gameBoard.whiteBoard);

    gameMessage.textContent = "";
    gameMessage.style.padding = 0;
    gameMessage.style.marginTop = 0;

    if (gameBoard.isGameOver()) {
        const winner = gameBoard.getWinner();
        let message = "";
        if (winner === 1) {
            message = `Black (${p1Type}) Wins!`;
        } else if (winner === 2) {
            message = `White (${p2Type}) Wins!`;
        } else {
            message = "Draw";
        }
        gameMessage.style.padding = "10px";
        gameMessage.style.marginTop = "15px";
        gameMessage.textContent = message;
        reviewButton.style.display = "inline-block";
        clearVisualization();
    } else if (gameBoard.getLegalMoves().length === 0) {
        const tempBoard = new OthelloBoard();
        tempBoard.blackBoard = gameBoard.blackBoard;
        tempBoard.whiteBoard = gameBoard.whiteBoard;
        tempBoard.currentPlayer = 3 - gameBoard.currentPlayer;

        if (tempBoard.getLegalMoves().length === 0) {
            // Both no moves -> Game Over
            gameBoard.isGameOver(); // Triggers internal state update if needed
            updateGameInfo();
        } else {
            const passedPlayerName = gameBoard.currentPlayer === 1 ? "Black" : "White";
            showTempMessage(`${passedPlayerName} passed!`);
            gameBoard.applyMove(-1);
            renderBoard();
            updateGameInfo();
            checkNextMove();
        }
    }
}

function showTempMessage(message) {
    tempMessage.textContent = message;
    tempMessage.classList.add("show");
    setTimeout(() => {
        tempMessage.classList.remove("show");
    }, 1500);
}

async function handleMove(move) {
    if (isHumanTurn()) {
        clearVisualization();
        gameBoard.applyMove(move);
        renderBoard();
        updateGameInfo();
        checkNextMove();
    }
}

function clearVisualization() {
    mainOverlay.innerHTML = "";
    const cells = document.querySelectorAll("#board .cell");
    cells.forEach((cell) => {
        cell.style.backgroundColor = "";
    });
}

function renderThinking(root) {
    const children = Object.values(root.children);
    if (children.length === 0) return;
    let maxVisits = 0;
    children.forEach((child) => {
        if (child.visits > maxVisits) maxVisits = child.visits;
    });
    const cells = document.querySelectorAll("#board .cell");
    if (settings.heatmap) {
        children.forEach((child) => {
            if (child.move === -1) return;

            const cell = cells[child.move];
            if (cell) {
                const opacity = maxVisits > 0 ? (child.visits / maxVisits) * 0.6 : 0;
                cell.style.backgroundColor = `rgba(255, 50, 50, ${opacity})`;
            }
        });
    }

    if (settings.lines) {
        children.sort((a, b) => b.visits - a.visits);
        const bestChild = children[0];
        if (bestChild && bestChild.move !== -1 && bestChild.visits > 1) {
            const lines = calculateFlipLines(gameBoard, bestChild.move);
            const firstCell = document.querySelector("#board .cell");
            const cellSize = firstCell ? firstCell.getBoundingClientRect().width : 55;
            drawLines(lines, mainOverlay, cellSize);
        }
    }
}

function indexToCoord(index) {
    if (index === -1) return "Pass";
    const col = index % 8;
    const row = Math.floor(index / 8);
    const colStr = String.fromCharCode(65 + col);
    const rowStr = (row + 1).toString();
    return colStr + rowStr;
}

async function makeAIMove() {
    if (gameBoard.isGameOver()) return;
    isThinking = true;
    
    // Determine which model to use
    const playerType = gameBoard.currentPlayer === 1 ? settings.black : settings.white;
    const model = loadedModels[playerType];
    
    if (!model) {
        console.error("Model not loaded:", playerType);
        isThinking = false;
        return;
    }

    clearVisualization();
    console.log(`${playerType.toUpperCase()} AI is thinking...`);
    
    // Yield to UI
    await new Promise((r) => setTimeout(r, 1));

    const mcts = new MCTS(model, MCTS_PUCT);
    const root = await mcts.search(gameBoard, MCTS_SIMS, (r) => renderThinking(r));
    const children = Object.values(root.children);
    
    if (children.length === 0) {
        console.warn("AI has no moves.");
        isThinking = false;
        return;
    }

    // Sort by visits
    children.sort((a, b) => b.visits - a.visits);
    const bestChild = children[0];
    const bestMove = bestChild.move;
    
    let logMsg = `--- ${playerType.toUpperCase()} AI Search ---
`;
    logMsg += `Best Move: ${indexToCoord(bestMove)} (Visits: ${bestChild.visits}, Q: ${(-bestChild.qValue).toFixed(4)})
`;
    children.slice(0, 5).forEach((child, i) => {
        logMsg += `${i + 1}. ${indexToCoord(child.move)}: Visits=${child.visits}, Q=${(-child.qValue).toFixed(4)}
`;
    });
    console.log(logMsg);

    // Update Future Predictions if available
    if (window.lastFutureRecon) {

    }

    await new Promise((r) => setTimeout(r, 1));
    clearVisualization();

    if (bestMove !== -1) {
        gameBoard.applyMove(bestMove);
    } else {
        console.log("AI Passes.");
        gameBoard.applyMove(-1);
    }

    renderBoard();
    updateGameInfo();
    isThinking = false;
    
    checkNextMove();
}

function renderMiniBoard(container, data, turnsAhead) {
    container.innerHTML = "";
    
    const blackBB = gameBoard.blackBoard;
    const whiteBB = gameBoard.whiteBoard;
    
    // Count current stones
    let currentStoneCount = 0;
    for(let i=0; i<64; i++) {
        const mask = 1n << BigInt(i);
        if ((blackBB & mask) || (whiteBB & mask)) {
            currentStoneCount++;
        }
    }
    
    // Target number of stones to show (Approximate)
    // For F10, we add a bit more buffer because the prediction is blurrier (Loss 0.14)
    const countBuffer = (turnsAhead === 10) ? 5 : 0;
    const targetCount = Math.min(64, currentStoneCount + turnsAhead + countBuffer);

    // Calculate score for each cell
    const cellScores = [];
    for(let i=0; i<64; i++) {
        const pB = data[i*2];
        const pW = data[i*2+1];
        cellScores.push({
            index: i,
            score: Math.max(pB, pW),
            probBlack: pB,
            probWhite: pW
        });
    }
    
    // Sort by score descending
    cellScores.sort((a, b) => b.score - a.score);
    
    // Determine threshold score based on Top-K
    let borderScore = 0;
    if (targetCount > 0 && targetCount <= 64) {
        borderScore = cellScores[targetCount - 1].score;
    }
    
    // --- Connectivity Filter Step ---
    const candidates = new Set();
    const existingStones = [];
    
    for (let i = 0; i < 64; i++) {
        const mask = 1n << BigInt(i);
        const hasStoneNow = ((blackBB & mask) !== 0n) || ((whiteBB & mask) !== 0n);
        
        const pB = data[i*2];
        const pW = data[i*2+1];
        let rawVal = Math.max(pB, pW);
        
        let isCandidate = false;
        if (hasStoneNow) {
            isCandidate = true;
            existingStones.push(i);
        } else if (rawVal >= borderScore && rawVal > 0.00001) {
            isCandidate = true;
        }
        
        if (isCandidate) {
            candidates.add(i);
        }
    }
    
    const connected = new Set();
    const distances = new Map();
    const queue = [];
    
    existingStones.forEach(idx => {
        if (!connected.has(idx)) {
            connected.add(idx);
            distances.set(idx, 0);
            queue.push(idx);
        }
    });
    
    if (existingStones.length === 0 && candidates.size > 0) {
        let bestIdx = cellScores[0].index;
        connected.add(bestIdx);
        distances.set(bestIdx, 0);
        queue.push(bestIdx);
    }

    const dirs = [-9, -8, -7, -1, 1, 7, 8, 9];
    
    // Allow much more distance for F10
    const maxDistance = (turnsAhead === 10) ? 25 : turnsAhead + 4; 

    while(queue.length > 0) {
        const curr = queue.shift();
        const currDist = distances.get(curr);
        
        if (currDist >= maxDistance) continue;

        const r = Math.floor(curr / 8);
        const c = curr % 8;
        
        for (let d of dirs) {
            let nextR = -1, nextC = -1;
            
            if (d === -9) { nextR = r-1; nextC = c-1; }
            else if (d === -8) { nextR = r-1; nextC = c; }
            else if (d === -7) { nextR = r-1; nextC = c+1; }
            else if (d === -1) { nextR = r; nextC = c-1; }
            else if (d === 1)  { nextR = r; nextC = c+1; }
            else if (d === 7)  { nextR = r+1; nextC = c-1; }
            else if (d === 8)  { nextR = r+1; nextC = c; }
            else if (d === 9)  { nextR = r+1; nextC = c+1; }
            
            if (nextR >= 0 && nextR < 8 && nextC >= 0 && nextC < 8) {
                const nextIdx = nextR * 8 + nextC;
                // Only traverse if it is a candidate
                if (candidates.has(nextIdx) && !connected.has(nextIdx)) {
                    connected.add(nextIdx);
                    distances.set(nextIdx, currDist + 1);
                    queue.push(nextIdx);
                }
            }
        }
    }
    // --------------------------------

    for (let i = 0; i < 64; i++) {
        const cell = document.createElement("div");
        cell.classList.add("mini-cell");
        
        let probBlack = data[i * 2];
        let probWhite = data[i * 2 + 1];

        // --- Fix: Parity Correction ---
        // If turnsAhead is odd (like 5), the perspective is flipped.
        // If we want to unify with F10 (even, same as current), 
        // we swap channels for odd turns.
        if (turnsAhead % 2 !== 0) {
            const temp = probBlack;
            probBlack = probWhite;
            probWhite = temp;
        }
        // ------------------------------

        let rawVal = Math.max(probBlack, probWhite);
        
        // Visibility Logic:
        // Must be a candidate AND must be connected to the main group
        let show = candidates.has(i) && connected.has(i);
        
        // Check existing stones again for opacity logic
        const mask = 1n << BigInt(i);
        const hasStoneNow = ((blackBB & mask) !== 0n) || ((whiteBB & mask) !== 0n);

        if (show) {
            const piece = document.createElement("div");
            piece.classList.add("mini-piece");
            
            // Color: strictly by model prediction
            let isBlackPred = probBlack > probWhite;
            
            if (isBlackPred) piece.classList.add("black");
            else piece.classList.add("white");
            
            if (hasStoneNow) {
                piece.style.opacity = 0.9;
            } else {
                piece.style.opacity = 0.6; 
            }
            
            cell.appendChild(piece);
        }
        container.appendChild(cell);
    }
}



reviewButton.addEventListener("click", () => {
    startDebugSession();
});

debugCloseBtn.addEventListener("click", () => {
    debugView.classList.add("hidden");
});

debugStartBtn.addEventListener("click", () => {
    replayIndex = 0;
    renderDebugStep(replayIndex);
});

function setupLongPress(btn, action) {
    let timeout;
    let interval;

    const start = (e) => {
        if (e.type === "touchstart") e.preventDefault();
        action();
        timeout = setTimeout(() => {
            interval = setInterval(action, 1);
        }, 1);
    };

    const stop = () => {
        clearTimeout(timeout);
        clearInterval(interval);
    };

    btn.addEventListener("mousedown", start);
    btn.addEventListener("touchstart", start);
    btn.addEventListener("mouseup", stop);
    btn.addEventListener("mouseleave", stop);
    btn.addEventListener("touchend", stop);
}

setupLongPress(debugPrevBtn, () => {
    if (replayIndex > 0) {
        replayIndex--;
        renderDebugStep(replayIndex);
    }
});

setupLongPress(debugNextBtn, () => {
    if (replayIndex < gameBoard.history.length - 1) {
        replayIndex++;
        renderDebugStep(replayIndex);
    }
});

debugEndBtn.addEventListener("click", () => {
    replayIndex = gameBoard.history.length - 1;
    if (replayIndex < 0) replayIndex = 0;
    renderDebugStep(replayIndex);
});

function startDebugSession() {
    debugView.classList.remove("hidden");
    replayIndex = 0;
    if (gameBoard.history.length > 0) {
        renderDebugStep(0);
    }
    debugView.scrollIntoView({ behavior: "smooth" });
}

function renderSmallBoard(boardInstance, elementId, highlightMove) {
    const el = document.getElementById(elementId);
    el.innerHTML = "";
    const blackPieces = boardInstance.blackBoard;
    const whitePieces = boardInstance.whiteBoard;

    for (let i = 0; i < 64; i++) {
        const cell = document.createElement("div");
        cell.classList.add("cell");
        if (i === highlightMove) {
            cell.classList.add("just-placed");
        }

        if ((blackPieces >> BigInt(i)) & 1n) {
            const piece = document.createElement("div");
            piece.classList.add("piece", "black");
            cell.appendChild(piece);
        } else if ((whitePieces >> BigInt(i)) & 1n) {
            const piece = document.createElement("div");
            piece.classList.add("piece", "white");
            cell.appendChild(piece);
        }
        el.appendChild(cell);
    }
}

function renderDebugStep(index) {
    if (index < 0 || index >= gameBoard.history.length) return;
    debugCounter.textContent = `Move: ${index + 1} / ${gameBoard.history.length}`;
    const tempBoard = new OthelloBoard();
    for (let i = 0; i < index; i++) {
        tempBoard.applyMove(gameBoard.history[i]);
    }
    const currentMove = gameBoard.history[index];
    renderSmallBoard(tempBoard, "debug-board-left", currentMove);
    let lines = [];
    if (currentMove !== -1) {
        lines = calculateFlipLines(tempBoard, currentMove);
    }

    tempBoard.applyMove(currentMove);
    renderSmallBoard(tempBoard, "debug-board-right", -1);
    drawDebugLines(lines);
}

function calculateFlipLines(board, moveBit) {
    if (moveBit === -1) return [];

    const lines = [];
    const playerBoard = board.currentPlayer === 1 ? board.blackBoard : board.whiteBoard;
    const enemyBoard = board.currentPlayer === 1 ? board.whiteBoard : board.blackBoard;

    const directions = [
        { shift: -9, dr: -1, dc: -1 },
        { shift: -8, dr: -1, dc: 0 },
        { shift: -7, dr: -1, dc: 1 },
        { shift: -1, dr: 0, dc: -1 },
        { shift: 1, dr: 0, dc: 1 },
        { shift: 7, dr: 1, dc: -1 },
        { shift: 8, dr: 1, dc: 0 },
        { shift: 9, dr: 1, dc: 1 },
    ];

    const moveMask = 1n << BigInt(moveBit);
    const { row: startR, col: startC } = board.getRowCol(moveBit);

    for (const dir of directions) {
        let current = moveMask;
        let potentiallyFlipped = 0n;
        let r = startR;
        let c = startC;

        for (let i = 0; i < 8; i++) {
            r += dir.dr;
            c += dir.dc;
            if (r < 0 || r >= 8 || c < 0 || c >= 8) break;

            const nextBit = BigInt(r * 8 + c);
            const nextMask = 1n << nextBit;

            if (nextMask & enemyBoard) {
                potentiallyFlipped |= nextMask;
            } else if (nextMask & playerBoard) {
                if (potentiallyFlipped !== 0n) {
                    lines.push({
                        x1: startC,
                        y1: startR,
                        x2: c,
                        y2: r,
                    });
                }
                break;
            } else {
                break;
            }
        }
    }
    return lines;
}

function drawLines(lines, targetSvg, cellSize) {
    targetSvg.innerHTML = "";
    const offset = cellSize / 2;

    lines.forEach((line) => {
        const x1 = line.x1 * cellSize + offset;
        const y1 = line.y1 * cellSize + offset;
        const x2 = line.x2 * cellSize + offset;
        const y2 = line.y2 * cellSize + offset;

        const svgLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
        svgLine.setAttribute("x1", x1);
        svgLine.setAttribute("y1", y1);
        svgLine.setAttribute("x2", x2);
        svgLine.setAttribute("y2", y2);
        svgLine.classList.add("debug-line");

        targetSvg.appendChild(svgLine);
    });
}

function drawDebugLines(lines) {
    drawLines(lines, debugOverlay, 40);
}

resetButton.addEventListener("click", () => {
    gameBoard.reset();
    initGame();
});

function loadSettings() {
    try {
        const saved = localStorage.getItem("reversiSettings");
        if (saved) {
            const parsed = JSON.parse(saved);
            settings = { ...settings, ...parsed };
        }
    } catch (e) {
        console.error("Failed to load settings", e);
    }
    optHeatmap.checked = settings.heatmap;
    optLines.checked = settings.lines;
    optLegal.checked = settings.legalMoves;
    optBlack.value = settings.black || "human";
    optWhite.value = settings.white || "moe1";
}

function saveSettings() {
    settings.heatmap = optHeatmap.checked;
    settings.lines = optLines.checked;
    settings.legalMoves = optLegal.checked;
    
    const oldBlack = settings.black;
    const oldWhite = settings.white;
    
    settings.black = optBlack.value;
    settings.white = optWhite.value;
    
    localStorage.setItem("reversiSettings", JSON.stringify(settings));
    
    renderBoard();
    
    if (!settings.heatmap) {
        const cells = document.querySelectorAll("#board .cell");
        cells.forEach((cell) => (cell.style.backgroundColor = ""));
    }
    if (!settings.lines) {
        mainOverlay.innerHTML = "";
    }
    
    if (oldBlack !== settings.black || oldWhite !== settings.white) {
        ensureModelsLoaded().then(() => {
            gameBoard.reset();
            initGame();
        });
    }
}

function initSettingsListeners() {
    settingsToggle.addEventListener("click", () => {
        settingsPanel.classList.toggle("open");
    });

    optHeatmap.addEventListener("change", saveSettings);
    optLines.addEventListener("change", saveSettings);
    optLegal.addEventListener("change", saveSettings);
    optBlack.addEventListener("change", saveSettings);
    optWhite.addEventListener("change", saveSettings);
}

async function startApp() {
    try {
        await tf.setBackend('webgl');
        console.log("Using TFJS backend:", tf.getBackend());
    } catch (e) {
        console.warn("WebGL backend failed, falling back. Error:", e);
    }
    initGame();
}

startApp();