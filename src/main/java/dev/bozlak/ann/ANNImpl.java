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
    public void train(
        float learningRate, 
        int trainingStepCount, 
        INDArray featureMatrix, 
        INDArray labelColumnMatrix,
        LossFunction lossFunction
    ) {
        int m = featureMatrix.columns();

        for (int i = 0; i < m; i++){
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
 
    public final void validateLayers(Layer[] layers){
        int layerCount = this.layers.length;
        for (int i = 0; i < layerCount - 1; i++){
            if (layers[i].getWeightMatrix().rows() != layers[i+1].getWeightMatrix().columns()){
                String message = String.format(
                    "Layer_%d weight matrix row size and Layer_%d weight matrix column size mismatch !!", 
                    i+1, 1+2
                );
                throw new RuntimeException(message);
            }
        }

        dev.bozlak.ann.activation_functions.ActivationFunction outputLayerActivationFunction 
            = layers[layerCount-1].getActivationFunction().getEnumActivationFunction();
        if (
            (outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.IDENTITY || 
            outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.RELU || 
            outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.SIGMOID)
            && layers[layerCount-1].getBiasMatrix().rows() != 1
        ){
            throw new RuntimeException("Output layer should has 1 neuron !!");
        }
    }

    

}
