package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;

public class ANNImpl implements ANN {

    private final Layer[] layers;

    public ANNImpl(Layer[] layerArray){
        this.validateLayers(layerArray);
        this.layers = layerArray;
    }

    @Override
    public INDArray apply(INDArray featureMatrix) {
        int layerCount = this.layers.length;
        INDArray predictMatrix = this.layers[0].apply(featureMatrix);

        for (int i = 1; i < layerCount; i++)
            predictMatrix = this.layers[i].apply(predictMatrix);
        return predictMatrix;
    }

    @Override
    public void trainWithSampleBySample(
        float learningRate,
        int trainingStepCount,
        INDArray featureMatrix,
        INDArray labelColumnMatrix,
        LossFunction lossFunction
    ) {
        int m = featureMatrix.columns();
        int layerCount = this.layers.length;
        
        INDArray iThSampleColumnMatrix;
        INDArray[] aColumnMatrices = new INDArray[layerCount];

        INDArray iThSampleLabelMatrix;

        INDArray[] DLoss_aOutputMatrices = new INDArray[layerCount];

        INDArray[] new_W_matrices = new INDArray[layerCount];
        INDArray[] new_B_columnMatrices = new INDArray[layerCount];
        
        for (int iThSampleIndex = 0; iThSampleIndex < m; iThSampleIndex++){
            iThSampleColumnMatrix = featureMatrix.getColumn(iThSampleIndex, true);  // keepDim = true;
            iThSampleLabelMatrix = labelColumnMatrix.getRow(iThSampleIndex, true);  // keepDim = true;

            aColumnMatrices[0] = this.layers[0].apply(iThSampleColumnMatrix);
            for (int layerIndex = 1; layerIndex < layerCount; layerIndex++){
                aColumnMatrices[layerIndex] = this.layers[layerIndex].apply( aColumnMatrices[layerIndex-1] );
            }

            for (int trainStepIndex = 0; trainStepIndex < trainingStepCount; trainStepIndex++){
                INDArray DLoss_aLastMatrix = lossFunction.dLoss_dyHat_matrix(
                    aColumnMatrices[layerCount-1], iThSampleLabelMatrix
                );  // DLoss_aLastMatrix = DLoss_nnPredictionMatrix. (1x1) dim. 

                // DLayer_layerOutputColumnMatrix Matrix Mul : 
                    DLoss_aOutputMatrices[layerCount-1] = DLoss_aLastMatrix;     
                    for (int layerIndex = layerCount-2; layerIndex > -1; layerIndex--){
                        INDArray DLayer_layerInputColumnMatrix 
                            = this.layers[layerIndex+1].dLayerOutputColumnMatrix_dLayerInputColumnMatrix(aColumnMatrices[layerIndex]);

                        DLoss_aOutputMatrices[layerIndex] = DLoss_aOutputMatrices[layerIndex+1].mmul(DLayer_layerInputColumnMatrix);
                    }
                // *******************************************
                for (int layerIndex = 0; layerIndex < layerCount; layerIndex++){
                    DLoss_aOutputMatrices[layerIndex] = DLoss_aOutputMatrices[layerIndex].transpose();
                }

                // Parameters updating : 
                    for (int layerIndex = layerCount-1; layerIndex > -1; layerIndex--){

                        // DLoss_W_matrix and DLoss_B_matrix :
                            INDArray layerInputColumnMatrix = (layerIndex == 0) ? iThSampleColumnMatrix : aColumnMatrices[layerIndex-1];
                            INDArray DLayerOutputColumnMatrix_W_matrix = this.layers[layerIndex]
                                .dLayerOutputColumnMatrix_dW_matrix(layerInputColumnMatrix);
                            INDArray DLoss_W_matrix = DLoss_aOutputMatrices[layerIndex].mul(DLayerOutputColumnMatrix_W_matrix);

                            INDArray DLayerOutputColumnMatrix_B_columnMatrix = this.layers[layerIndex]
                                .dLayerOutputColumnMatrix_dB_matrix(layerInputColumnMatrix);
                            INDArray DLoss_B_columnMatrix = DLoss_aOutputMatrices[layerIndex].mul(DLayerOutputColumnMatrix_B_columnMatrix);
                        // *********************************** 

                        // New_W_matrix and New_B_columnMatrix :
                            DLoss_W_matrix.muli((-1.0)*learningRate).addi(
                                this.layers[layerIndex].getWeightMatrix()
                            );
                            DLoss_B_columnMatrix.muli((-1.0)*learningRate).addi(
                                this.layers[layerIndex].getBiasMatrix()
                            );

                            new_W_matrices[layerIndex] = DLoss_W_matrix;
                            new_B_columnMatrices[layerIndex] = DLoss_B_columnMatrix;
                        // *************************************
                    }

                    // Updating all parameters : 
                        for (int layerIndex = 0; layerIndex < layerCount; layerIndex++){
                            this.layers[layerIndex].updateWeightMatrix(
                                new_W_matrices[layerIndex]
                            );
                            this.layers[layerIndex].updateBiasMatrix(
                                new_B_columnMatrices[layerIndex]
                            );
                        }
                    // *************************

                    // Updating aColumnMatrices : 
                        for (int forwardPropIndex = 0; forwardPropIndex < layerCount; forwardPropIndex++){
                            if (forwardPropIndex != 0) {
                                aColumnMatrices[forwardPropIndex] = this.layers[forwardPropIndex]
                                    .apply(aColumnMatrices[forwardPropIndex-1]);
                            } else {
                                aColumnMatrices[forwardPropIndex] = this.layers[forwardPropIndex]
                                    .apply(iThSampleColumnMatrix);
                            }
                        }
                    // **************************
                // *********************
            }
        }
        
    }

    @Override
    public void trainWithFullDatasetBatch(
        float learningRate, 
        int trainingStepCount, 
        INDArray featureMatrix, 
        INDArray labelColumnMatrix, 
        LossFunction lossFunction
    ) {
        int m = featureMatrix.columns();
        int layerCount = this.layers.length;

        INDArray labelRowMatrix = labelColumnMatrix.transpose();   // (m x 1) -> (1 x m)

        INDArray[] aMatrices = new INDArray[layerCount];        

        INDArray[] new_W_matrices = new INDArray[layerCount];
        INDArray[] new_B_columnMatrices = new INDArray[layerCount];

        float meanLearningRate = learningRate / m;                 // "/ m" : cost = mean of the m losses

        for (int trainStepIndex = 0; trainStepIndex < trainingStepCount; trainStepIndex++){

            // Forward propagation (all samples at once) :
                aMatrices[0] = this.layers[0].apply(featureMatrix);
                for (int layerIndex = 1; layerIndex < layerCount; layerIndex++){
                    aMatrices[layerIndex] = this.layers[layerIndex].apply( aMatrices[layerIndex-1] );
                }
            // *******************************************

            // Backward propagation :
                INDArray DLoss_aMatrix = lossFunction.dLoss_dyHat_matrix(
                    aMatrices[layerCount-1], labelRowMatrix
                );  // (n_l x m) = (1 x m)

                for (int layerIndex = layerCount-1; layerIndex > -1; layerIndex--){
                    INDArray layerInputMatrix = (layerIndex == 0) ? featureMatrix : aMatrices[layerIndex-1];

                    // DLoss_z = DLoss_a  (elementwise multiplication)  Dg(z)   --> (n_i x m)
                    INDArray DLoss_zMatrix = DLoss_aMatrix.mul(
                        this.layers[layerIndex].dLayerOutput_dz_columnMatrix(layerInputMatrix)
                    );

                    // (n_i x m) . (m x n_{i-1}) = (n_i x n_{i-1}) : sum of the m per-sample gradients
                    INDArray DLoss_W_matrix = DLoss_zMatrix.mmul(layerInputMatrix.transpose());
                    // sum over the samples (columns) --> (n_i x 1)
                    INDArray DLoss_B_columnMatrix = DLoss_zMatrix.sum(true, 1);

                    // DLoss_a of the previous layer. Uses the OLD weight matrix : parameters are updated after the loop.
                    if (layerIndex > 0) {
                        DLoss_aMatrix = this.layers[layerIndex].getWeightMatrix().transpose().mmul(DLoss_zMatrix);
                    }

                    // New_W_matrix and New_B_columnMatrix :
                    new_W_matrices[layerIndex] = this.layers[layerIndex].getWeightMatrix()
                        .sub( DLoss_W_matrix.muli(meanLearningRate) );
                    new_B_columnMatrices[layerIndex] = this.layers[layerIndex].getBiasMatrix()
                        .sub( DLoss_B_columnMatrix.muli(meanLearningRate) );
                }
            // **********************

            // Updating all parameters :
                for (int layerIndex = 0; layerIndex < layerCount; layerIndex++){
                    this.layers[layerIndex].updateWeightMatrix(new_W_matrices[layerIndex]);
                    this.layers[layerIndex].updateBiasMatrix(new_B_columnMatrices[layerIndex]);
                }
            // *************************
        }

    }

    @Override
    public Layer[] getLayers() {
        return this.layers;
    }

    @Override
    public int getLayerCount() {
        return this.layers.length;
    }

    public final void validateLayers(Layer[] layers) {
        int layerCount = layers.length;
        for (int i = 0; i < layerCount - 1; i++) {
            if (layers[i].getWeightMatrix().rows() != layers[i + 1].getWeightMatrix().columns()) {
                String message = String.format(
                        "Layer_%d weight matrix row size and Layer_%d weight matrix column size mismatch !!",
                        i + 1, i + 2);
                throw new RuntimeException(message);
            }
        }

        dev.bozlak.ann.activation_functions.ActivationFunction outputLayerActivationFunction = layers[layerCount - 1]
                .getActivationFunction().getEnumActivationFunction();
        if ((outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.IDENTITY ||
                outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.RELU ||
                outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.SIGMOID)
                && layers[layerCount - 1].getBiasMatrix().rows() != 1) {
            throw new RuntimeException("Output layer should has 1 neuron !!");
        }
    }




}
