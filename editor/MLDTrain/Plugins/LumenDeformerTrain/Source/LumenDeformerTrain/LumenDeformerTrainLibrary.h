#pragma once

#include "Kismet/BlueprintFunctionLibrary.h"
#include "Templates/SubclassOf.h"
#include "LumenDeformerTrainLibrary.generated.h"

class UMLDeformerAsset;
class UMLDeformerModel;

/** What the ML Deformer editor's buttons do, callable from Python. Each call opens the asset's editor if it is not open. */
UCLASS()
class ULumenDeformerTrainLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** The model inside the asset; its training settings are ordinary editor properties. */
	UFUNCTION(BlueprintCallable, Category = "ML Deformer")
	static UMLDeformerModel* GetModel(UMLDeformerAsset* Asset);

	/** Change the model type. The skeletal mesh and the training animations carry over, as in the editor. Null on failure. */
	UFUNCTION(BlueprintCallable, Category = "ML Deformer")
	static UMLDeformerModel* SwitchModel(UMLDeformerAsset* Asset, TSubclassOf<UMLDeformerModel> ModelType);

	/** Tell the editor that settings changed from outside, and say whether the Train button would be enabled. */
	UFUNCTION(BlueprintCallable, Category = "ML Deformer")
	static bool IsReadyToTrain(UMLDeformerAsset* Asset);

	/** Press Train and wait, without dialogs. True when training finished and the engine loaded the trained network. */
	UFUNCTION(BlueprintCallable, Category = "ML Deformer")
	static bool Train(UMLDeformerAsset* Asset);
};
