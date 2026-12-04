// ================================================================
// ml-engine.js  —  Neural Network running 100% in the browser
// No server. No API. No Python. Pure JavaScript.
//
// WHAT THIS FILE CONTAINS:
//   1. NeuralNetwork class  — forward pass, backprop, train, predict
//   2. DataProcessor        — normalize & encode raw inputs
//   3. ModelManager         — save/load model weights to localStorage
//   4. Trainer              — orchestrate training with progress events
// ================================================================

// ── 1. NEURAL NETWORK CLASS ──────────────────────────────────────
class NeuralNetwork {
  /**
   * layers: array of neuron counts per layer
   * e.g. [12, 16, 8, 1] means:
   *   12 inputs → 16 hidden → 8 hidden → 1 output
   */
  constructor(layers = [12, 16, 8, 1]) {
    this.layers = layers;
    this.weights = [];   // Weight matrices between layers
    this.biases = [];    // Bias vectors for each layer
    this._initWeights();
  }

  // Initialize weights randomly using Xavier/Glorot initialization
  // This helps the network train faster and more stably
  _initWeights() {
    this.weights = [];
    this.biases = [];
    for (let i = 0; i < this.layers.length - 1; i++) {
      const rows = this.layers[i + 1];
      const cols = this.layers[i];
      const scale = Math.sqrt(2.0 / cols); // Xavier scale

      // Create weight matrix (rows × cols)
      const W = [];
      for (let r = 0; r < rows; r++) {
        const row = [];
        for (let c = 0; c < cols; c++) {
          row.push((Math.random() * 2 - 1) * scale);
        }
        W.push(row);
      }
      this.weights.push(W);

      // Create bias vector (rows × 1), initialized to 0
      this.biases.push(new Array(rows).fill(0));
    }
  }

  // Sigmoid activation: squashes any number to 0–1
  // This is what lets the network output a "probability"
  _sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  _sigmoidDeriv(x) { return x * (1 - x); } // derivative (for backprop)

  // ReLU activation for hidden layers (faster training)
  _relu(x) { return Math.max(0, x); }
  _reluDeriv(x) { return x > 0 ? 1 : 0; }

  // Matrix × vector multiplication
  _matVecMul(M, v) {
    return M.map(row => row.reduce((sum, w, j) => sum + w * v[j], 0));
  }

  // ── FORWARD PASS ──
  // Given inputs, compute output by passing through all layers
  forward(inputs) {
    this._activations = [inputs]; // Store for backprop
    let current = inputs;

    for (let l = 0; l < this.weights.length; l++) {
      const raw = this._matVecMul(this.weights[l], current)
                     .map((v, i) => v + this.biases[l][i]);

      // Last layer: sigmoid (gives probability 0-1)
      // Hidden layers: relu (faster learning)
      const isLast = l === this.weights.length - 1;
      current = raw.map(v => isLast ? this._sigmoid(v) : this._relu(v));
      this._activations.push(current);
    }
    return current;
  }

  // ── BACKWARD PASS (Backpropagation) ──
  // Compare prediction to actual, calculate how much each weight contributed
  // to the error, then update weights to reduce error
  backward(target, learningRate = 0.01) {
    const L = this.weights.length;
    const deltas = new Array(L);

    // Output layer delta: (prediction - target) × sigmoid_deriv
    const output = this._activations[L];
    deltas[L - 1] = output.map((o, i) => {
      const err = o - target[i];
      return err * this._sigmoidDeriv(o);
    });

    // Hidden layer deltas: propagate error backwards
    for (let l = L - 2; l >= 0; l--) {
      const act = this._activations[l + 1];
      deltas[l] = act.map((a, i) => {
        let err = 0;
        for (let k = 0; k < this.weights[l + 1].length; k++) {
          err += this.weights[l + 1][k][i] * deltas[l + 1][k];
        }
        return err * this._reluDeriv(a);
      });
    }

    // Update weights using gradient descent
    for (let l = 0; l < L; l++) {
      for (let i = 0; i < this.weights[l].length; i++) {
        for (let j = 0; j < this.weights[l][i].length; j++) {
          this.weights[l][i][j] -= learningRate * deltas[l][i] * this._activations[l][j];
        }
        this.biases[l][i] -= learningRate * deltas[l][i];
      }
    }

    // Return loss (mean squared error)
    const output2 = this._activations[L];
    return target.reduce((sum, t, i) => sum + Math.pow(output2[i] - t, 2), 0) / target.length;
  }

  // ── PREDICT ──
  predict(inputs) {
    return this.forward(inputs)[0]; // Single output value 0-1
  }

  // ── SERIALIZE / DESERIALIZE ──
  toJSON() {
    return { layers: this.layers, weights: this.weights, biases: this.biases };
  }

  fromJSON(data) {
    this.layers = data.layers;
    this.weights = data.weights;
    this.biases = data.biases;
  }
}


// ── 2. DATA PROCESSOR ─────────────────────────────────────────────
const DataProcessor = {
  // Feature ranges discovered from dataset analysis
  ranges: {
    age:          { min: 18,  max: 35  },
    screen:       { min: 3,   max: 12  },
    social:       { min: 0.5, max: 6   },
    gaming:       { min: 0,   max: 4   },
    work:         { min: 0,   max: 8   },
    sleep:        { min: 4.5, max: 9   },
    notif:        { min: 20,  max: 250 },
    opens:        { min: 15,  max: 180 },
    weekend:      { min: 3.5, max: 15  },
  },

  norm(v, min, max) {
    return Math.max(0, Math.min(1, (v - min) / (max - min)));
  },

  // Convert a raw dataset row [age, gender, screen, ...label] to {input, output}
  processRow(row) {
    const [age, gender, screen, social, gaming, work, sleep, notif, opens, weekend, stress, impact, label] = row;
    const r = this.ranges;
    return {
      input: [
        this.norm(age,     r.age.min,     r.age.max),
        gender,            // already 0/0.5/1
        this.norm(screen,  r.screen.min,  r.screen.max),
        this.norm(social,  r.social.min,  r.social.max),
        this.norm(gaming,  r.gaming.min,  r.gaming.max),
        this.norm(work,    r.work.min,    r.work.max),
        this.norm(sleep,   r.sleep.min,   r.sleep.max),
        this.norm(notif,   r.notif.min,   r.notif.max),
        this.norm(opens,   r.opens.min,   r.opens.max),
        this.norm(weekend, r.weekend.min, r.weekend.max),
        stress,            // already 0/0.5/1
        impact,            // already 0/1
      ],
      output: [label]
    };
  },

  // Convert form inputs (user-facing values) to normalized input vector
  formToInput(form) {
    const gMap = { Male: 0, Female: 1, Other: 0.5 };
    const sMap = { Low: 0, Medium: 0.5, High: 1 };
    const iMap = { No: 0, Yes: 1 };
    const r = this.ranges;
    return [
      this.norm(form.age,       r.age.min,     r.age.max),
      gMap[form.gender] ?? 0.5,
      this.norm(form.screen,    r.screen.min,  r.screen.max),
      this.norm(form.social,    r.social.min,  r.social.max),
      this.norm(form.gaming,    r.gaming.min,  r.gaming.max),
      this.norm(form.work,      r.work.min,    r.work.max),
      this.norm(form.sleep,     r.sleep.min,   r.sleep.max),
      this.norm(form.notif,     r.notif.min,   r.notif.max),
      this.norm(form.opens,     r.opens.min,   r.opens.max),
      this.norm(form.weekend,   r.weekend.min, r.weekend.max),
      sMap[form.stress] ?? 0.5,
      iMap[form.impact] ?? 0,
    ];
  }
};


// ── 3. MODEL MANAGER — localStorage save/load ──────────────────────
const ModelManager = {
  KEY_MODEL:   'phonecheck_model_v1',
  KEY_METRICS: 'phonecheck_metrics_v1',

  save(net, metrics) {
    try {
      localStorage.setItem(this.KEY_MODEL,   JSON.stringify(net.toJSON()));
      localStorage.setItem(this.KEY_METRICS, JSON.stringify(metrics));
      return true;
    } catch(e) { console.error('Save failed', e); return false; }
  },

  load(net) {
    try {
      const raw = localStorage.getItem(this.KEY_MODEL);
      if (!raw) return false;
      net.fromJSON(JSON.parse(raw));
      return true;
    } catch(e) { console.error('Load failed', e); return false; }
  },

  getMetrics() {
    try {
      const raw = localStorage.getItem(this.KEY_METRICS);
      return raw ? JSON.parse(raw) : null;
    } catch(e) { return null; }
  },

  isTrained() {
    return !!localStorage.getItem(this.KEY_MODEL);
  },

  clear() {
    localStorage.removeItem(this.KEY_MODEL);
    localStorage.removeItem(this.KEY_METRICS);
  }
};


// ── 4. TRAINER — orchestrates training with progress callbacks ──────
const Trainer = {
  net: null,

  // Train in async batches so the browser UI stays responsive
  async train(onProgress, onComplete) {
    this.net = new NeuralNetwork([12, 20, 12, 1]);

    // Prepare data
    const processed = DATASET.map(row => DataProcessor.processRow(row));

    // Shuffle
    for (let i = processed.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [processed[i], processed[j]] = [processed[j], processed[i]];
    }

    // 80/20 split
    const splitIdx = Math.floor(processed.length * 0.8);
    const trainSet = processed.slice(0, splitIdx);
    const testSet  = processed.slice(splitIdx);

    const EPOCHS = 30;      // Full passes through data
    const LR = 0.015;       // Learning rate
    const BATCH = 250;      // Records per async chunk

    let epoch = 0;

    const runEpoch = () => new Promise(resolve => {
      let totalLoss = 0;

      // Shuffle training set each epoch
      for (let i = trainSet.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [trainSet[i], trainSet[j]] = [trainSet[j], trainSet[i]];
      }

      let idx = 0;
      const processBatch = () => {
        const end = Math.min(idx + BATCH, trainSet.length);
        for (; idx < end; idx++) {
          this.net.forward(trainSet[idx].input);
          totalLoss += this.net.backward(trainSet[idx].output, LR);
        }
        if (idx < trainSet.length) {
          setTimeout(processBatch, 0); // yield to browser
        } else {
          resolve(totalLoss / trainSet.length);
        }
      };
      processBatch();
    });

    for (epoch = 0; epoch < EPOCHS; epoch++) {
      const loss = await runEpoch();
      const pct = Math.round(((epoch + 1) / EPOCHS) * 100);
      onProgress(pct, epoch + 1, EPOCHS, loss.toFixed(5));
      await new Promise(r => setTimeout(r, 0)); // yield after each epoch
    }

    // Evaluate on test set
    let correct = 0, tp = 0, fp = 0, tn = 0, fn = 0;
    for (const record of testSet) {
      const pred = this.net.predict(record.input) > 0.5 ? 1 : 0;
      const actual = record.output[0];
      if (pred === actual) correct++;
      if (pred === 1 && actual === 1) tp++;
      if (pred === 1 && actual === 0) fp++;
      if (pred === 0 && actual === 0) tn++;
      if (pred === 0 && actual === 1) fn++;
    }

    const accuracy  = correct / testSet.length;
    const precision = (tp + fp) > 0 ? tp / (tp + fp) : 0;
    const recall    = (tp + fn) > 0 ? tp / (tp + fn) : 0;
    const f1_score  = (precision + recall) > 0 
      ? 2 * (precision * recall) / (precision + recall) 
      : 0;

    console.log("========== MODEL EVALUATION ==========");
    console.log("Confusion Matrix:");
    console.log("TP:", tp, "FP:", fp);
    console.log("FN:", fn, "TN:", tn);

    console.log("\nMetrics:");
    console.log("Accuracy :", (accuracy * 100).toFixed(2) + "%");
    console.log("Precision:", (precision * 100).toFixed(2) + "%");
    console.log("Recall   :", (recall * 100).toFixed(2) + "%");
    console.log("F1 Score :", (f1_score * 100).toFixed(2) + "%");
    console.log("======================================");
    
    const metrics = {
      accuracy, precision, recall, f1_score,
      tp, fp, tn, fn,
      testSize: testSet.length,
      trainSize: trainSet.length,
      trainedAt: new Date().toISOString(),
      datasetSize: DATASET.length
    };

    ModelManager.save(this.net, metrics);
    onComplete(metrics);
  },

  predict(formData) {
    if (!this.net) {
      this.net = new NeuralNetwork([12, 20, 12, 1]);
      if (!ModelManager.load(this.net)) return null;
    }
    const input = DataProcessor.formToInput(formData);
    return this.net.predict(input);
  }
};


// ── DATASET STATISTICS (computed once, used by dashboard) ─────────
const DatasetStats = {
  _cache: null,
  
  compute() {
    if (this._cache) return this._cache;
    const d = DATASET;
    const total = d.length;
    const addicted = d.filter(r => r[12] === 1).length;

    // Distributions
    const stressDist = {Low:0, Medium:0, High:0};
    const addLevelMap = {0:'None', 1:'Mild', 2:'Moderate', 3:'Severe'};
    const addDist = {None:0, Mild:0, Moderate:0, Severe:0};
    const genderDist = {Male:0, Female:0, Other:0};
    const gRev = {0:'Male', 1:'Female', 0.5:'Other'};
    const sRev = {0:'Low', 0.5:'Medium', 1:'High'};
    const ageGroups = {'18-20':0,'21-24':0,'25-28':0,'29-32':0,'33+':0};

    // Addiction level from screen time thresholds
    const avgScreen = { None:[], Mild:[], Moderate:[], Severe:[] };

    let totalScreen = 0, totalSleep = 0, totalNotif = 0;

    d.forEach(r => {
      const [age, gender, screen, social, gaming, work, sleep, notif,,,stress,,label] = r;
      totalScreen += screen;
      totalSleep  += sleep;
      totalNotif  += notif;

      stressDist[sRev[stress]] = (stressDist[sRev[stress]] || 0) + 1;
      genderDist[gRev[gender] || 'Other']++;

      // Assign age group
      if (age <= 20) ageGroups['18-20']++;
      else if (age <= 24) ageGroups['21-24']++;
      else if (age <= 28) ageGroups['25-28']++;
      else if (age <= 32) ageGroups['29-32']++;
      else ageGroups['33+']++;

      // Addiction level bucket by screen time
      let lvl;
      if (screen < 5) lvl = 'None';
      else if (screen < 7) lvl = 'Mild';
      else if (screen < 9) lvl = 'Moderate';
      else lvl = 'Severe';
      addDist[lvl]++;
      avgScreen[lvl].push(screen);
    });

    const avg = arr => arr.length ? (arr.reduce((a,b)=>a+b,0)/arr.length).toFixed(1) : 0;

    this._cache = {
      total, addicted, notAddicted: total - addicted,
      addictionRate: (addicted/total*100).toFixed(1),
      avgScreen: (totalScreen/total).toFixed(1),
      avgSleep:  (totalSleep/total).toFixed(1),
      avgNotif:  Math.round(totalNotif/total),
      stressDist, addDist, genderDist, ageGroups,
      avgScreenByLevel: {
        None:     avg(avgScreen.None),
        Mild:     avg(avgScreen.Mild),
        Moderate: avg(avgScreen.Moderate),
        Severe:   avg(avgScreen.Severe),
      }
    };
    return this._cache;
  }
};