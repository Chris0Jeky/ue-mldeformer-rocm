#include "LumenDeformerTrainLibrary.h"

#include "MLDeformerAsset.h"
#include "MLDeformerEditorModel.h"
#include "MLDeformerEditorToolkit.h"
#include "MLDeformerModel.h"
#include "MLDeformerTestHelpers.h"
#include "Misc/OutputDeviceRedirector.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, LumenDeformerTrain)

using namespace UE::MLDeformer;

// The engine reports success after a cancelled training, and may after one whose Python raised. Both leave a line in LogPython.
struct FTrainingLog : FOutputDevice
{
	TAtomic<bool> bStopped{false};

	FTrainingLog() { GLog->FlushThreadedLogs(); GLog->AddOutputDevice(this); }
	virtual ~FTrainingLog() override { GLog->RemoveOutputDevice(this); }
	virtual bool CanBeUsedOnAnyThread() const override { return true; }
	virtual bool CanBeUsedOnMultipleThreads() const override { return true; }

	virtual void Serialize(const TCHAR* Text, ELogVerbosity::Type Verbosity, const FName& Category) override
	{
		static const FName Python(TEXT("LogPython"));
		if (Category != Python) return;
		const ELogVerbosity::Type Level = ELogVerbosity::Type(Verbosity & ELogVerbosity::VerbosityMask);
		if (Level <= ELogVerbosity::Error || (Level == ELogVerbosity::Warning && (FCString::Stristr(Text, TEXT("cancel")) || FCString::Stristr(Text, TEXT("abort"))))) bStopped = true;
	}
};

static FMLDeformerEditorModel* ReadyModel(FMLDeformerEditorToolkit* Editor)
{
	FMLDeformerEditorModel* Active = Editor ? Editor->GetActiveModel() : nullptr;
	if (Active)
	{
		Active->UpdateEditorInputInfo();
		Active->UpdateIsReadyForTrainingState();
	}
	return Active && Active->IsReadyForTraining() ? Active : nullptr;
}

UMLDeformerModel* ULumenDeformerTrainLibrary::GetModel(UMLDeformerAsset* Asset)
{
	return Asset ? Asset->GetModel() : nullptr;
}

UMLDeformerModel* ULumenDeformerTrainLibrary::SwitchModel(UMLDeformerAsset* Asset, TSubclassOf<UMLDeformerModel> ModelType)
{
	FMLDeformerEditorToolkit* Editor = FMLDeformerTestHelpers::OpenAssetEditor(Asset);
	return Editor && Editor->SwitchModelType(ModelType, true) ? Asset->GetModel() : nullptr;
}

bool ULumenDeformerTrainLibrary::IsReadyToTrain(UMLDeformerAsset* Asset)
{
	return ReadyModel(FMLDeformerTestHelpers::OpenAssetEditor(Asset)) != nullptr;
}

bool ULumenDeformerTrainLibrary::Train(UMLDeformerAsset* Asset)
{
	FMLDeformerEditorToolkit* Editor = FMLDeformerTestHelpers::OpenAssetEditor(Asset);
	// FMLDeformerEditorToolkit::Train check()s its inputs, so an unready asset would end the editor.
	if (!ReadyModel(Editor)) return false;
	FTrainingLog Log;
	const bool bTrained = Editor->Train(true) && Editor->GetActiveModel()->IsTrained();
	GLog->FlushThreadedLogs();
	return bTrained && !Log.bStopped;
}
