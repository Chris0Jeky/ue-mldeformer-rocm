using UnrealBuildTool;

public class MLDTrain : ModuleRules
{
	public MLDTrain(ReadOnlyTargetRules Target) : base(Target) { PCHUsage = PCHUsageMode.NoPCHs; PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" }); }
}
