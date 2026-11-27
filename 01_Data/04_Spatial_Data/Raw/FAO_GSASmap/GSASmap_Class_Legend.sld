<?xml version="1.0" encoding="UTF-8"?><sld:StyledLayerDescriptor xmlns="http://www.opengis.net/sld" xmlns:sld="http://www.opengis.net/sld" xmlns:gml="http://www.opengis.net/gml" xmlns:ogc="http://www.opengis.net/ogc" version="1.0.0">
    <sld:NamedLayer>
        <sld:Name>GSASmap:GSASmap (Topsoil)</sld:Name>
        <sld:UserStyle>
            <sld:Name>GSAS-SASC</sld:Name>
            <sld:IsDefault>1</sld:IsDefault>
            <sld:FeatureTypeStyle>
                <sld:Name>name</sld:Name>
                <sld:Rule>
                    <sld:RasterSymbolizer>
                        <sld:ChannelSelection>
                            <sld:GrayChannel>
                                <sld:SourceChannelName>1</sld:SourceChannelName>
                                <sld:ContrastEnhancement>
                                    <sld:GammaValue>1.0</sld:GammaValue>
                                </sld:ContrastEnhancement>
                            </sld:GrayChannel>
                        </sld:ChannelSelection>
                        <sld:ColorMap type="values">
                            <sld:ColorMapEntry color="#EEBE2F" opacity="0" quantity="15" label=" No Data"/>
                            <sld:ColorMapEntry color="#edffc9" quantity="1" label="NONE"/>
                            <sld:ColorMapEntry color="#ffe5d9" quantity="2" label="Slightly Saline"/>
                            <sld:ColorMapEntry color="#fdccb8" quantity="3" label="Moderately Saline"/>
                            <sld:ColorMapEntry color="#fcaf93" quantity="4" label="Strongly Saline"/>
                            <sld:ColorMapEntry color="#fc8f6f" quantity="5" label="Very Strongly Saline"/>
                            <sld:ColorMapEntry color="#fc7050" quantity="6" label="Extremely Saline"/>
                            <sld:ColorMapEntry color="#b08ce9" quantity="7" label="Saline-Sodic"/>
                            <sld:ColorMapEntry color="#529dcc" quantity="8" label="Slightly Sodic"/>
                            <sld:ColorMapEntry color="#1c6cb1" quantity="9" label="Moderately Sodic"/>
                            <sld:ColorMapEntry color="#08519c" quantity="10" label="Strongly Sodic"/>
                            <sld:ColorMapEntry color="#08306b" quantity="11" label="Very Strongly Sodic"/>
                        </sld:ColorMap>
                        <sld:ContrastEnhancement/>
                    </sld:RasterSymbolizer>
                </sld:Rule>
            </sld:FeatureTypeStyle>
        </sld:UserStyle>
    </sld:NamedLayer>
</sld:StyledLayerDescriptor>

